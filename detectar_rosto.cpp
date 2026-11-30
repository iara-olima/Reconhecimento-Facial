/*
============================================================
detectar_rosto.cpp  -  DETECÇÃO (YuNet) + ALINHAMENTO + RECORTE 100x120
============================================================
Pré-processador do sistema LBPH. Recebe fotos "soltas" (corpo inteiro,
câmera de segurança, etc.), acha o rosto com o YuNet, alinha pelos
5 pontos faciais (olhos, nariz, cantos da boca) e salva um BMP em
tons de cinza 100x120 com o MESMO enquadramento das imagens de treino.

Use o mesmo programa para gerar as imagens de TREINO e as de TESTE.
Assim o lbph.c / reconhecimento_n.c recebem sempre rostos recortados
do mesmo jeito.

Uso:
  Uma foto:
    ./detectar_rosto foto.jpg saida.bmp
    ./detectar_rosto foto.jpg saida.bmp --debug debug.png

  Várias fotos (uma por linha em lista.txt), saídas em uma pasta:
    ./detectar_rosto --lista lista.txt --pasta rostos/
    (gera rostos/<nome>.bmp e rostos/lista_imagens.txt)

  Opções:
    --modelo ARQ.onnx    modelo YuNet (padrão: face_detection_yunet_2023mar.onnx)
    --score 0.7          confiança mínima da detecção
    --escala N           amplia a imagem N vezes antes de detectar
                         (padrão 0 = automático para imagens pequenas)
    --todos              salva todos os rostos (nome_1.bmp, nome_2.bmp...)
                         (padrão: só o maior rosto)
    --debug ARQ.png      desenha caixa e pontos faciais na foto original
    --pontos x1 y1 ... x5 y5
                         pula a detecção e usa pontos marcados à mão, na ordem:
                         olho da pessoa-direita (esq. da imagem), olho da
                         pessoa-esquerda, ponta do nariz, canto da boca
                         direito, canto da boca esquerdo

Modelo: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
  (o .onnx fica no git-lfs: o link "raw" devolve só um ponteiro de ~130 bytes.
   Baixe pelo botão "Download" da página do arquivo no GitHub, ou use
   "git clone" com git-lfs instalado. O arquivo correto tem ~230 KB)

Compilar:
  g++ -std=c++17 -O2 detectar_rosto.cpp -o detectar_rosto $(pkg-config --cflags --libs opencv4)
============================================================
*/

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/* Tem que ser igual ao LARGURA_ALVO / ALTURA_ALVO do lbph.c */
static const int LARGURA_ALVO = 100;
static const int ALTURA_ALVO  = 120;

/*
Posição dos 5 pontos faciais dentro do recorte 100x120, MEDIDA nas imagens
de treino (iara.jpg e iara_1.jpg: olhos em y~49, nariz y~74, boca y~89).
Ordem: olho da pessoa-direita (esq. da imagem), olho da pessoa-esquerda,
nariz, canto da boca direito, canto da boca esquerdo.
Se o enquadramento do seu treino for outro, ajuste aqui.
*/
static const std::array<cv::Point2f, 5> MODELO = {{
    {32.f, 49.f}, {68.f, 49.f}, {50.f, 74.f}, {38.f, 89.f}, {62.f, 89.f}
}};

struct Opcoes {
    std::string modelo = "face_detection_yunet_2022mar.onnx";
    float score = 0.7f;
    double escala = 0.0;       // 0 = automático
    bool todos = false;
    std::string debug;
    bool manual = false;
    std::array<cv::Point2f, 5> pontosManuais;
};

struct Rosto {
    cv::Rect2f caixa;
    std::array<cv::Point2f, 5> pts;
    float score = 1.f;
};

/* Garante a ordem esquerda/direita (por via das dúvidas quanto à ordem do modelo). */
static void ordenarPontos(Rosto &r) {
    if (r.pts[0].x > r.pts[1].x) std::swap(r.pts[0], r.pts[1]);
    if (r.pts[3].x > r.pts[4].x) std::swap(r.pts[3], r.pts[4]);
}

/* ---------- Detecção com YuNet ---------- */
static std::vector<Rosto> detectar(cv::Ptr<cv::FaceDetectorYN> &det, const cv::Mat &img, double escalaPedida) {
    double escala = escalaPedida;
    if (escala <= 0.0) {                       // automático: imagens pequenas são ampliadas
        int maior = std::max(img.cols, img.rows);
        escala = (maior < 640) ? std::min(8.0, 640.0 / maior) : 1.0;
    }

    cv::Mat entrada;
    if (escala > 1.0) cv::resize(img, entrada, cv::Size(), escala, escala, cv::INTER_CUBIC);
    else { entrada = img; escala = 1.0; }

    /* O YuNet exige largura e altura MULTIPLAS DE 32. Com outro tamanho, dois ramos
       da rede ficam com formas diferentes e o OpenCV lanca "Eltwise ... Assertion
       failed". Completa com borda preta a direita/embaixo: as coordenadas dos
       rostos nao mudam e nada e deformado. */
    const int divisor = 32;
    int largPad = ((entrada.cols + divisor - 1) / divisor) * divisor;
    int altPad  = ((entrada.rows + divisor - 1) / divisor) * divisor;
    cv::Mat acolchoada;
    cv::copyMakeBorder(entrada, acolchoada, 0, altPad - entrada.rows, 0, largPad - entrada.cols,
                       cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    det->setInputSize(acolchoada.size());
    cv::Mat faces;
    det->detect(acolchoada, faces);

    std::vector<Rosto> res;
    for (int i = 0; i < faces.rows; i++) {
        Rosto r;
        r.caixa = cv::Rect2f(faces.at<float>(i, 0) / escala, faces.at<float>(i, 1) / escala,
                             faces.at<float>(i, 2) / escala, faces.at<float>(i, 3) / escala);
        for (int k = 0; k < 5; k++)
            r.pts[k] = cv::Point2f(faces.at<float>(i, 4 + 2 * k) / escala, faces.at<float>(i, 5 + 2 * k) / escala);
        r.score = faces.at<float>(i, 14);
        ordenarPontos(r);
        res.push_back(r);
    }
    std::sort(res.begin(), res.end(), [](const Rosto &a, const Rosto &b) {
        return a.caixa.area() > b.caixa.area();
    });
    return res;
}

/* ---------- Alinhamento: transformação de similaridade (rotação + escala + translação) ---------- */
static cv::Mat alinhar(const cv::Mat &cinza, const Rosto &r) {
    std::vector<cv::Point2f> origem(r.pts.begin(), r.pts.end());
    std::vector<cv::Point2f> destino(MODELO.begin(), MODELO.end());

    cv::Mat M = cv::estimateAffinePartial2D(origem, destino, cv::noArray(), cv::LMEDS);
    if (M.empty()) return cv::Mat();

    cv::Mat base = cinza;
    double s = std::sqrt(M.at<double>(0, 0) * M.at<double>(0, 0) + M.at<double>(1, 0) * M.at<double>(1, 0));

    /* Rosto grande (câmera de alta resolução): reduz com INTER_AREA antes
       para evitar serrilhado ao encolher muito. */
    if (s < 0.7) {
        cv::resize(cinza, base, cv::Size(), s, s, cv::INTER_AREA);
        for (auto &p : origem) p *= static_cast<float>(s);
        M = cv::estimateAffinePartial2D(origem, destino, cv::noArray(), cv::LMEDS);
        if (M.empty()) return cv::Mat();
    }

    cv::Mat saida;
    cv::warpAffine(base, saida, M, cv::Size(LARGURA_ALVO, ALTURA_ALVO), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return saida;
}

/* ---------- Desenho de depuração ---------- */
static void desenharDebug(cv::Mat &img, const std::vector<Rosto> &rostos) {
    for (size_t i = 0; i < rostos.size(); i++) {
        const Rosto &r = rostos[i];
        cv::rectangle(img, r.caixa, cv::Scalar(0, 255, 0), 1);
        cv::putText(img, std::to_string(i + 1), r.caixa.tl() + cv::Point2f(2, 12),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 255, 0), 1);
        for (int k = 0; k < 5; k++) {
            cv::circle(img, r.pts[k], 2, cv::Scalar(0, 0, 255), -1);
            cv::putText(img, std::to_string(k), r.pts[k] + cv::Point2f(3, -3),
                        cv::FONT_HERSHEY_SIMPLEX, 0.3, cv::Scalar(255, 0, 0), 1);
        }
    }
}

/* ---------- Processa uma imagem; devolve quantos rostos foram salvos ---------- */
static int processarImagem(const std::string &entrada, const fs::path &destinoSemExt, const Opcoes &op,
                           cv::Ptr<cv::FaceDetectorYN> &det, std::vector<std::string> &saidas) {
    cv::Mat img = cv::imread(entrada, cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "FALHA ao ler: " << entrada << "\n";
        return 0;
    }

    std::vector<Rosto> rostos;
    if (op.manual) {
        Rosto r;
        r.pts = op.pontosManuais;
        ordenarPontos(r);
        float dx = r.pts[1].x - r.pts[0].x;
        r.caixa = cv::Rect2f(r.pts[0].x - dx * 0.5f, r.pts[0].y - dx * 0.8f, dx * 2.f, dx * 2.6f);
        rostos.push_back(r);
    } else {
        try {
            rostos = detectar(det, img, op.escala);
        } catch (const cv::Exception &e) {
            std::cerr << "Erro no detector YuNet ao processar " << entrada << " (" << img.cols << "x"
                      << img.rows << "):\n" << e.what() << "\n"
                      << "Se persistir: atualize o OpenCV ou troque o modelo (--modelo).\n";
            return 0;
        }
    }

    if (rostos.empty()) {
        std::cerr << "Nenhum rosto encontrado em: " << entrada
                  << " (tente --score 0.5 ou --escala 4)\n";
        return 0;
    }
    if (!op.todos && rostos.size() > 1) rostos.resize(1);   // só o maior

    cv::Mat cinza;
    cv::cvtColor(img, cinza, cv::COLOR_BGR2GRAY);

    int salvos = 0;
    for (size_t i = 0; i < rostos.size(); i++) {
        cv::Mat rosto = alinhar(cinza, rostos[i]);
        if (rosto.empty()) { std::cerr << "Falha no alinhamento de " << entrada << "\n"; continue; }

        fs::path destino = destinoSemExt;
        if (op.todos) destino += "_" + std::to_string(i + 1);
        destino += ".bmp";

        if (!cv::imwrite(destino.string(), rosto)) {      // 1 canal -> BMP 8 bits
            std::cerr << "Erro ao gravar " << destino << "\n";
            continue;
        }
        std::cout << "OK: " << entrada << " -> " << destino.string()
                  << "  (score " << rostos[i].score << ", caixa " << (int)rostos[i].caixa.width
                  << "x" << (int)rostos[i].caixa.height << ")\n";
        saidas.push_back(destino.string());
        salvos++;
    }

    if (!op.debug.empty()) {
        desenharDebug(img, rostos);
        cv::imwrite(op.debug, img);
    }
    return salvos;
}

static void uso() {
    std::cout <<
        "Uso:\n"
        "  detectar_rosto foto.jpg saida.bmp [opcoes]\n"
        "  detectar_rosto --lista lista.txt --pasta rostos/ [opcoes]\n"
        "Opcoes: --modelo ARQ.onnx --score 0.7 --escala N --todos --debug ARQ.png\n"
        "        --pontos x1 y1 x2 y2 x3 y3 x4 y4 x5 y5   (sem detector)\n";
}

int main(int argc, char **argv) {
    Opcoes op;
    std::string entrada, saida, lista, pasta;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--modelo" && i + 1 < argc) op.modelo = argv[++i];
        else if (a == "--score" && i + 1 < argc) op.score = std::stof(argv[++i]);
        else if (a == "--escala" && i + 1 < argc) op.escala = std::stod(argv[++i]);
        else if (a == "--todos") op.todos = true;
        else if (a == "--debug" && i + 1 < argc) op.debug = argv[++i];
        else if (a == "--lista" && i + 1 < argc) lista = argv[++i];
        else if (a == "--pasta" && i + 1 < argc) pasta = argv[++i];
        else if (a == "--pontos" && i + 10 < argc) {
            op.manual = true;
            for (int k = 0; k < 5; k++) {
                op.pontosManuais[k].x = std::stof(argv[++i]);
                op.pontosManuais[k].y = std::stof(argv[++i]);
            }
        }
        else if (!a.empty() && a[0] != '-') { if (entrada.empty()) entrada = a; else saida = a; }
        else { std::cerr << "Argumento desconhecido ou incompleto: " << a << "\n"; uso(); return 1; }
    }

    bool modoLote = !lista.empty();
    if (modoLote ? pasta.empty() : (entrada.empty() || saida.empty())) { uso(); return 1; }

    /* --- cria o detector (a menos que use pontos manuais) --- */
    cv::Ptr<cv::FaceDetectorYN> det;
    if (!op.manual) {
        try {
            det = cv::FaceDetectorYN::create(op.modelo, "", cv::Size(320, 320), op.score, 0.3f, 5000);
        } catch (const cv::Exception &e) {
            std::cerr << "Erro ao carregar o modelo '" << op.modelo << "':\n" << e.what() << "\n"
                      << "Confira o caminho do .onnx (arquivo de ~230 KB, nao um ponteiro git-lfs de ~130 bytes)\n"
                      << "e a versao do OpenCV (versoes antigas podem nao suportar o modelo 2023mar:\n"
                      << "atualize o OpenCV ou use o modelo 2022mar).\n";
            return 1;
        }
        if (det.empty()) { std::cerr << "Nao foi possivel criar o detector YuNet.\n"; return 1; }
    }

    /* --- uma foto --- */
    if (!modoLote) {
        fs::path p(saida);
        fs::path destino = p.parent_path() / p.stem();
        if (!p.parent_path().empty()) fs::create_directories(p.parent_path());
        std::vector<std::string> saidas;
        return processarImagem(entrada, destino, op, det, saidas) > 0 ? 0 : 1;
    }

    /* --- lote --- */
    std::ifstream arq(lista);
    if (!arq) { std::cerr << "Erro: nao consegui abrir '" << lista << "'\n"; return 1; }
    fs::create_directories(pasta);

    std::vector<std::string> todasSaidas;
    std::string linha;
    int lidas = 0, falhas = 0;
    while (std::getline(arq, linha)) {
        while (!linha.empty() && (linha.back() == '\r' || linha.back() == '\n' || linha.back() == ' ')) linha.pop_back();
        if (linha.size() < 4) continue;
        lidas++;
        fs::path destino = fs::path(pasta) / fs::path(linha).stem();
        if (processarImagem(linha, destino, op, det, todasSaidas) == 0) falhas++;
    }

    std::ofstream out((fs::path(pasta) / "lista_imagens.txt").string());
    for (const auto &s : todasSaidas) out << s << "\n";

    std::cout << "\n==========================================\n"
              << "Imagens lidas: " << lidas << " | sem rosto/falhas: " << falhas
              << " | rostos salvos: " << todasSaidas.size() << "\n"
              << "Lista para o lbph: " << (fs::path(pasta) / "lista_imagens.txt").string() << "\n"
              << "==========================================\n";
    return falhas == lidas ? 1 : 0;
}