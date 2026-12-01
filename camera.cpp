/*
============================================================
camera.cpp  -  RECONHECIMENTO FACIAL AO VIVO (webcam do notebook)
============================================================
Fluxo por quadro:  webcam -> YuNet (detecta + 5 pontos) -> alinhamento
(IGUAL ao do detectar_rosto.cpp) -> recorte 100x120 -> pipeline de
lbph_comum.h (Tan&Triggs + máscara + LTP + histogramas 10x12) -> menor
distância qui-quadrado por pessoa -> decisão com limiar -> voto dos
últimos quadros (evita o nome "piscar").

A galeria é montada na partida a partir de rostos/lista_imagens.txt
(rostos já alinhados 100x120), com o mesmo aumento de dados do lbph_n.
O limiar é calibrado sozinho (leave-one-out) na partida; dá para
ajustar ao vivo.

TECLAS
  q / ESC : sair
  + / -   : aumenta / diminui o limiar (mais permissivo / mais rígido)
  r       : volta ao limiar calibrado
  d       : mostra/oculta a janela do rosto pré-processado (o que o LTP "vê")
  c       : CADASTRAR o rosto atual: digite o nome NA JANELA (letras e _),
            ENTER confirma, ESC cancela. Salva em rostos/, grava em
            lista_imagens.txt e já passa a reconhecer.

COMPILAR (Linux, com OpenCV >= 4.5.4):
  g++ -std=c++17 -O2 camera.cpp -o camera $(pkg-config --cflags --libs opencv4)

USO
  ./camera                       (webcam 0, modelo YuNet 2022mar)
  ./camera --camera 1            (outra webcam)
  ./camera --limiar 124          (limiar fixo)
  ./camera --modelo face_detection_yunet_2023mar.onnx   (OpenCV >= 4.8)
  ./camera --fonte foto.jpg --sem-janela --quadros 1    (teste sem câmera)
============================================================
*/
#define LBPH_SEM_LEITORES
#include "lbph_comum.h"

#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <ctime>
#include <deque>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

/* Posição dos 5 pontos no recorte 100x120. TEM QUE SER IGUAL ao detectar_rosto.cpp. */
static const std::array<cv::Point2f, 5> MODELO = {{
    {32.f, 49.f}, {68.f, 49.f}, {50.f, 74.f}, {38.f, 89.f}, {62.f, 89.f}
}};

struct Rosto {
    cv::Rect2f caixa;
    std::array<cv::Point2f, 5> pts;
    float score = 1.f;
};

/* ---------------- Detecção (YuNet) ---------------- */
static void ordenarPontos(Rosto &r) {
    if (r.pts[0].x > r.pts[1].x) std::swap(r.pts[0], r.pts[1]);
    if (r.pts[3].x > r.pts[4].x) std::swap(r.pts[3], r.pts[4]);
}

static std::vector<Rosto> detectar(cv::Ptr<cv::FaceDetectorYN> &det, const cv::Mat &quadro) {
    /* detecta numa cópia reduzida (rápido); as coordenadas voltam à escala original */
    double f = std::min(1.0, 640.0 / std::max(quadro.cols, quadro.rows));
    cv::Mat peq;
    if (f < 1.0) cv::resize(quadro, peq, cv::Size(), f, f, cv::INTER_AREA); else peq = quadro;

    /* YuNet exige largura e altura múltiplas de 32 */
    int lp = ((peq.cols + 31) / 32) * 32, ap = ((peq.rows + 31) / 32) * 32;
    cv::Mat acol;
    cv::copyMakeBorder(peq, acol, 0, ap - peq.rows, 0, lp - peq.cols, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    det->setInputSize(acol.size());
    cv::Mat faces;
    det->detect(acol, faces);

    std::vector<Rosto> res;
    for (int i = 0; i < faces.rows; i++) {
        Rosto r;
        r.caixa = cv::Rect2f(faces.at<float>(i, 0) / f, faces.at<float>(i, 1) / f,
                             faces.at<float>(i, 2) / f, faces.at<float>(i, 3) / f);
        for (int k = 0; k < 5; k++)
            r.pts[k] = cv::Point2f(faces.at<float>(i, 4 + 2 * k) / f, faces.at<float>(i, 5 + 2 * k) / f);
        r.score = faces.at<float>(i, 14);
        ordenarPontos(r);
        res.push_back(r);
    }
    std::sort(res.begin(), res.end(), [](const Rosto &a, const Rosto &b) { return a.caixa.area() > b.caixa.area(); });
    return res;
}

/* ---------------- Alinhamento (cópia fiel do detectar_rosto.cpp) ---------------- */
static cv::Mat alinhar(const cv::Mat &cinza, const Rosto &r) {
    std::vector<cv::Point2f> origem(r.pts.begin(), r.pts.end());
    std::vector<cv::Point2f> destino(MODELO.begin(), MODELO.end());
    cv::Mat M = cv::estimateAffinePartial2D(origem, destino, cv::noArray(), cv::LMEDS);
    if (M.empty()) return cv::Mat();

    cv::Mat base = cinza;
    double s = std::sqrt(M.at<double>(0, 0) * M.at<double>(0, 0) + M.at<double>(1, 0) * M.at<double>(1, 0));
    if (s < 0.7) {   /* rosto grande: reduz com INTER_AREA antes, para não serrilhar */
        cv::resize(cinza, base, cv::Size(), s, s, cv::INTER_AREA);
        for (auto &p : origem) p *= static_cast<float>(s);
        M = cv::estimateAffinePartial2D(origem, destino, cv::noArray(), cv::LMEDS);
        if (M.empty()) return cv::Mat();
    }
    cv::Mat saida;
    cv::warpAffine(base, saida, M, cv::Size(LARGURA_ALVO, ALTURA_ALVO), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return saida;
}

/* ---------------- Galeria ---------------- */
struct Galeria {
    std::vector<double *> vec;
    std::vector<int> pessoa, foto, original;
    std::vector<std::string> nomes;
    int proximaFoto = 0;

    int indicePessoa(const std::string &nome) {
        for (size_t i = 0; i < nomes.size(); i++) if (nomes[i] == nome) return (int)i;
        nomes.push_back(nome);
        return (int)nomes.size() - 1;
    }

    /* adiciona uma foto (rosto 100x120, 8 bits) com todas as variantes de aumento */
    void adicionar(const cv::Mat &rosto, const std::string &nome) {
        int p = indicePessoa(nome), id = proximaFoto++;
        uint8_t *variantes[MAX_VARIANTES];
        int nv = gerarVariantes(rosto.data, variantes, AUMENTO_GALERIA);
        uint8_t *cs = (uint8_t *)malloc(NPIX), *ci = (uint8_t *)malloc(NPIX);
        for (int v = 0; v < nv; v++) {
            rostoParaCodigos(variantes[v], cs, ci);
            double *h = (double *)malloc(TAMANHO_VETOR_LBPH * sizeof(double));
            histogramasLBPH(cs, ci, h);
            vec.push_back(h); pessoa.push_back(p); foto.push_back(id); original.push_back(v == 0);
            free(variantes[v]);
        }
        free(cs); free(ci);
    }

    size_t fotos() const { return (size_t)proximaFoto; }
};

static std::string rotuloDe(const std::string &caminho) {
    char r[256];
    extrair_rotulo(caminho.c_str(), r, sizeof(r));
    return r;
}

static bool carregarGaleria(Galeria &g, const std::string &lista) {
    std::ifstream f(lista);
    if (!f) { std::cerr << "Erro: nao achei '" << lista << "' (rode na pasta do projeto).\n"; return false; }
    std::string linha;
    while (std::getline(f, linha)) {
        while (!linha.empty() && (linha.back() == '\r' || linha.back() == '\n' || linha.back() == ' ')) linha.pop_back();
        if (linha.size() < 4) continue;
        cv::Mat im = cv::imread(linha, cv::IMREAD_GRAYSCALE);
        if (im.empty()) { std::cerr << "Aviso: nao li " << linha << "\n"; continue; }
        if (im.cols != LARGURA_ALVO || im.rows != ALTURA_ALVO)
            cv::resize(im, im, cv::Size(LARGURA_ALVO, ALTURA_ALVO), 0, 0, cv::INTER_AREA);
        g.adicionar(im, rotuloDe(linha));
    }
    return !g.vec.empty();
}

/* ---------------- Identificação ---------------- */
struct Id {
    int pessoa = -1, segunda = -1;
    double d = 1e300, d2 = 1e300;
};

static Id identificar(const Galeria &g, const cv::Mat &rosto, double *vetorSaida) {
    uint8_t *cs = (uint8_t *)malloc(NPIX), *ci = (uint8_t *)malloc(NPIX);
    rostoParaCodigos(rosto.data, cs, ci);
    histogramasLBPH(cs, ci, vetorSaida);
    free(cs); free(ci);

    std::vector<double> dmin(g.nomes.size(), 1e300);
    for (size_t i = 0; i < g.vec.size(); i++) {
        double d = chi2(vetorSaida, g.vec[i], TAMANHO_VETOR_LBPH);
        if (d < dmin[g.pessoa[i]]) dmin[g.pessoa[i]] = d;
    }
    Id r;
    for (size_t p = 0; p < dmin.size(); p++) {
        if (dmin[p] < r.d) { r.d2 = r.d; r.segunda = r.pessoa; r.d = dmin[p]; r.pessoa = (int)p; }
        else if (dmin[p] < r.d2) { r.d2 = dmin[p]; r.segunda = (int)p; }
    }
    return r;
}

/* ---------------- Acompanhamento + voto (estabiliza o nome) ---------------- */
struct Track {
    cv::Point2f c; float tam = 0; std::deque<int> votos; int visto = 0;
};

static const int JANELA_VOTOS = 7, MIN_VOTOS = 4;

static std::string limpar(std::string s) { for (auto &c : s) if (c == '_') c = ' '; return s; }

static void texto(cv::Mat &img, const std::string &t, cv::Point p, double esc, cv::Scalar cor, int esp = 1) {
    cv::putText(img, t, p, cv::FONT_HERSHEY_SIMPLEX, esc, cv::Scalar(0, 0, 0), esp + 2, cv::LINE_AA);
    cv::putText(img, t, p, cv::FONT_HERSHEY_SIMPLEX, esc, cor, esp, cv::LINE_AA);
}

static cv::Mat mostrarPreprocessado(const cv::Mat &rosto) {
    float *im = (float *)malloc(NPIX * sizeof(float));
    normalizarIluminacao(rosto.data, im);
    cv::Mat v(ALTURA_ALVO, LARGURA_ALVO, CV_8U);
    for (int i = 0; i < NPIX; i++) {
        float x = USAR_TT ? im[i] * 40.f + 128.f : im[i];
        v.data[i] = g_mascara[i] ? (uint8_t)std::max(0.f, std::min(255.f, x)) : 0;
    }
    free(im);
    cv::Mat grande;
    cv::resize(v, grande, cv::Size(), 3, 3, cv::INTER_NEAREST);
    return grande;
}

int main(int argc, char **argv) {
    int idCamera = 0, quadrosMax = 0, largPedida = 0, altPedida = 0;
    std::string modelo = "face_detection_yunet_2022mar.onnx", pasta = "rostos", lista, fonte;
    float score = 0.7f;
    double limiar = 124.5;
    bool limiarFixo = false, semJanela = false, debug = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto prox = [&](const char *n) -> const char * {
            if (i + 1 >= argc) { std::cerr << "Falta valor para " << n << "\n"; exit(1); }
            return argv[++i];
        };
        if (a == "--camera") idCamera = atoi(prox("--camera"));
        else if (a == "--modelo") modelo = prox("--modelo");
        else if (a == "--pasta") pasta = prox("--pasta");
        else if (a == "--lista") lista = prox("--lista");
        else if (a == "--score") score = (float)atof(prox("--score"));
        else if (a == "--limiar") { limiar = atof(prox("--limiar")); limiarFixo = true; }
        else if (a == "--fonte") fonte = prox("--fonte");
        else if (a == "--quadros") quadrosMax = atoi(prox("--quadros"));
        else if (a == "--largura") largPedida = atoi(prox("--largura"));
        else if (a == "--altura") altPedida = atoi(prox("--altura"));
        else if (a == "--sem-janela") semJanela = true;
        else if (a == "--debug") debug = true;
        else { std::cerr << "Argumento desconhecido: " << a << "\n"; return 1; }
    }
    if (lista.empty()) lista = pasta + "/lista_imagens.txt";
    const double limiarCalibrado0 = limiar;

    inicializarLBPH();

    /* ---- galeria ---- */
    Galeria gal;
    if (!carregarGaleria(gal, lista)) return 1;
    double limiarCal = limiarCalibrado0;
    auto recalibrar = [&]() {
        double lim, eer; int ac, nt;
        if (calibrarLimiar(gal.vec.data(), gal.pessoa.data(), gal.foto.data(), gal.original.data(),
                           (int)gal.vec.size(), (int)gal.nomes.size(), &lim, &eer, &ac, &nt)) {
            limiarCal = lim;
            std::cout << "Calibracao (leave-one-out): rank-1 " << ac << "/" << nt << ", EER "
                      << eer * 100 << "%, limiar " << lim << "\n";
        } else {
            std::cout << "Calibracao impossivel (precisa >= 2 fotos por pessoa); usando limiar " << limiarCal << "\n";
        }
        if (!limiarFixo) limiar = limiarCal;
    };
    recalibrar();
    std::cout << "Galeria: " << gal.fotos() << " fotos, " << gal.nomes.size() << " pessoas, "
              << gal.vec.size() << " assinaturas | limiar " << limiar << "\n";

    /* ---- detector ---- */
    cv::Ptr<cv::FaceDetectorYN> det;
    try { det = cv::FaceDetectorYN::create(modelo, "", cv::Size(320, 320), score, 0.3f, 5000); }
    catch (const cv::Exception &e) { std::cerr << "Erro ao carregar o modelo '" << modelo << "':\n" << e.what() << "\n"; return 1; }

    /* ---- fonte de vídeo ---- */
    cv::VideoCapture cap;
    cv::Mat estatica;
    if (!fonte.empty()) {
        estatica = cv::imread(fonte, cv::IMREAD_COLOR);
        if (estatica.empty()) { cap.open(fonte); if (!cap.isOpened()) { std::cerr << "Nao abri '" << fonte << "'\n"; return 1; } }
    } else {
        cap.open(idCamera);
        if (!cap.isOpened()) {
            std::cerr << "Nao consegui abrir a camera " << idCamera << ". Tente --camera 1, feche outros apps que usam a camera,\n"
                         "e no Linux confira permissao em /dev/video*.\n";
            return 1;
        }
        if (largPedida > 0) cap.set(cv::CAP_PROP_FRAME_WIDTH, largPedida);
        if (altPedida > 0) cap.set(cv::CAP_PROP_FRAME_HEIGHT, altPedida);
    }

    const char *JANELA = "Reconhecimento Facial (q = sair)";
    if (!semJanela) cv::namedWindow(JANELA, cv::WINDOW_AUTOSIZE);

    std::vector<Track> tracks;
    cv::Mat quadro, cinza, ultimoRosto;
    double *vetor = (double *)malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    int n = 0;
    double fps = 0;
    bool digitando = false;            /* modo "digitar nome" (dentro da janela, sem travar o vídeo) */
    std::string nomeDigitado;
    cv::Mat rostoCadastro;             /* rosto congelado no momento em que apertou 'c' */
    std::string aviso; int avisoAte = 0;
    auto t0 = std::chrono::steady_clock::now();

    while (true) {
        if (!estatica.empty()) quadro = estatica.clone();
        else if (!cap.read(quadro) || quadro.empty()) { std::cerr << "Fim do video / falha ao ler a camera.\n"; break; }
        n++;

        cv::cvtColor(quadro, cinza, cv::COLOR_BGR2GRAY);
        std::vector<Rosto> rostos = detectar(det, quadro);

        ultimoRosto.release();
        int nProc = 0;
        for (auto &r : rostos) {
            if (nProc >= 5) break;
            cv::Mat rosto = alinhar(cinza, r);
            if (rosto.empty()) continue;
            nProc++;
            if (ultimoRosto.empty()) ultimoRosto = rosto;

            cv::Rect cx((int)r.caixa.x, (int)r.caixa.y, (int)r.caixa.width, (int)r.caixa.height);
            cv::Point2f centro(r.caixa.x + r.caixa.width / 2, r.caixa.y + r.caixa.height / 2);

            Id id = identificar(gal, rosto, vetor);
            int voto = (id.pessoa >= 0 && id.d <= limiar) ? id.pessoa : -1;

            /* acompanhamento simples por proximidade do centro */
            Track *t = nullptr;
            for (auto &k : tracks) if (k.visto != n && cv::norm(k.c - centro) < 0.6f * k.tam) { t = &k; break; }
            if (!t) { tracks.push_back(Track()); t = &tracks.back(); }
            t->c = centro; t->tam = std::max(r.caixa.width, r.caixa.height); t->visto = n;
            t->votos.push_back(voto);
            if ((int)t->votos.size() > JANELA_VOTOS) t->votos.pop_front();

            std::vector<int> cont(gal.nomes.size() + 1, 0);
            for (int v : t->votos) cont[v < 0 ? gal.nomes.size() : v]++;
            int melhorIdx = (int)(std::max_element(cont.begin(), cont.end()) - cont.begin());
            int melhorCont = cont[melhorIdx];
            bool pequeno = r.caixa.width < 60;

            std::string rotulo; cv::Scalar cor;
            if ((int)t->votos.size() < MIN_VOTOS) { rotulo = "analisando..."; cor = cv::Scalar(0, 255, 255); }
            else if (melhorCont < MIN_VOTOS) { rotulo = "indeciso"; cor = cv::Scalar(0, 200, 255); }
            else if (melhorIdx == (int)gal.nomes.size()) { rotulo = "DESCONHECIDO"; cor = cv::Scalar(0, 0, 255); }
            else { rotulo = limpar(gal.nomes[melhorIdx]); cor = cv::Scalar(0, 220, 0); }
            if (pequeno) { rotulo += " (rosto pequeno)"; }

            double pct = std::max(0.0, std::min(100.0, (1.0 - id.d / (2.0 * limiar)) * 100.0));
            char buf[200];
            snprintf(buf, sizeof buf, "d=%.0f  prox=%.0f%%", id.d, pct);
            if (!semJanela) {
                cv::rectangle(quadro, cx, cor, 2);
                texto(quadro, rotulo, cv::Point(cx.x, std::max(18, cx.y - 8)), 0.7, cor, 2);
                texto(quadro, buf, cv::Point(cx.x, cx.y + cx.height + 18), 0.5, cv::Scalar(255, 255, 255));
                if (id.pessoa >= 0) texto(quadro, "mais proximo: " + limpar(gal.nomes[id.pessoa]),
                                          cv::Point(cx.x, cx.y + cx.height + 36), 0.45, cv::Scalar(200, 200, 200));
                if (id.segunda >= 0 && (id.d2 - id.d) / id.d2 < 0.05)
                    texto(quadro, "ambiguo c/ " + limpar(gal.nomes[id.segunda]),
                          cv::Point(cx.x, cx.y + cx.height + 52), 0.45, cv::Scalar(0, 200, 255));
            } else {
                std::cout << "quadro " << n << ": " << rotulo << " | mais proximo "
                          << (id.pessoa >= 0 ? gal.nomes[id.pessoa] : "-") << " d=" << id.d
                          << " (2o: " << (id.segunda >= 0 ? gal.nomes[id.segunda] : "-") << " " << id.d2 << ") limiar " << limiar << "\n";
            }
        }
        tracks.erase(std::remove_if(tracks.begin(), tracks.end(), [&](const Track &k) { return n - k.visto > 10; }), tracks.end());

        if (rostos.empty() && semJanela) std::cout << "quadro " << n << ": nenhum rosto\n";

        auto t1 = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(t1 - t0).count();
        t0 = t1;
        if (dt > 0) fps = 0.9 * fps + 0.1 * (1.0 / dt);

        if (!semJanela) {
            char hud[200];
            snprintf(hud, sizeof hud, "limiar %.1f %s | %.0f fps | galeria: %zu pessoas | c=cadastrar +/-=limiar d=debug q=sair",
                     limiar, limiarFixo ? "(fixo)" : "(auto)", fps, gal.nomes.size());
            texto(quadro, hud, cv::Point(8, quadro.rows - 10), 0.45, cv::Scalar(255, 255, 255));
            if (digitando) {
                cv::rectangle(quadro, cv::Rect(0, 0, quadro.cols, 62), cv::Scalar(0, 0, 0), cv::FILLED);
                texto(quadro, "CADASTRAR - digite o nome e aperte ENTER (ESC cancela):", cv::Point(8, 22), 0.55, cv::Scalar(0, 255, 255));
                texto(quadro, nomeDigitado + "_", cv::Point(8, 50), 0.8, cv::Scalar(255, 255, 255), 2);
            } else if (n < avisoAte) {
                texto(quadro, aviso, cv::Point(8, 24), 0.6, cv::Scalar(0, 255, 0), 2);
            }
            cv::imshow(JANELA, quadro);
            if (debug && !ultimoRosto.empty()) cv::imshow("pre-processado (o que o LTP ve)", mostrarPreprocessado(ultimoRosto));

            int k = cv::waitKey(1) & 0xFF;
            if (digitando) {
                if (k == 27) { digitando = false; aviso = "Cadastro cancelado"; avisoAte = n + 60; }
                else if (k == 13 || k == 10) {
                    digitando = false;
                    if (nomeDigitado.empty()) { aviso = "Nome vazio; cancelado"; avisoAte = n + 60; }
                    else {
                        char ts[64]; std::time_t tt = std::time(nullptr);
                        std::strftime(ts, sizeof ts, "%Y%m%d_%H%M%S", std::localtime(&tt));
                        std::string arq = pasta + "/" + nomeDigitado + "_" + ts + ".bmp";
                        if (cv::imwrite(arq, rostoCadastro)) {
                            std::ofstream(lista, std::ios::app) << arq << "\n";
                            gal.adicionar(rostoCadastro, nomeDigitado);
                            std::cout << "Cadastrado: " << arq << "\n";
                            recalibrar();
                            aviso = "Cadastrado: " + nomeDigitado; avisoAte = n + 90;
                        } else {
                            std::cout << "Erro ao salvar " << arq << " (a pasta existe?)\n";
                            aviso = "ERRO ao salvar (pasta existe?)"; avisoAte = n + 90;
                        }
                    }
                }
                else if (k == 8 || k == 127) { if (!nomeDigitado.empty()) nomeDigitado.pop_back(); }
                else if (isalpha(k)) { if (nomeDigitado.size() < 30) nomeDigitado += (char)tolower(k); }
                else if (k == ' ' || k == '_') { if (!nomeDigitado.empty() && nomeDigitado.size() < 30) nomeDigitado += '_'; }
            }
            else if (k == 'q' || k == 27) break;
            else if (k == '+' || k == '=') { limiar *= 1.05; limiarFixo = true; }
            else if (k == '-' || k == '_') { limiar /= 1.05; limiarFixo = true; }
            else if (k == 'r') { limiarFixo = false; limiar = limiarCal; }
            else if (k == 'd') { debug = !debug; if (!debug) cv::destroyWindow("pre-processado (o que o LTP ve)"); }
            else if (k == 'c') {
                if (ultimoRosto.empty()) { aviso = "Nenhum rosto para cadastrar"; avisoAte = n + 60; }
                else { rostoCadastro = ultimoRosto.clone(); nomeDigitado.clear(); digitando = true; }
            }
        }
        if (quadrosMax > 0 && n >= quadrosMax) break;
    }
    free(vetor);
    return 0;
}