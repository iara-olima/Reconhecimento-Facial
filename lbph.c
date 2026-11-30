#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <jpeglib.h>

/*
============================================================
CONFIGURAÇÕES
============================================================
*/

// Tamanho dos blocos utilizados pelo MB-LBP.
#define BLOCO 3

/*
============================================================
CONFIGURAÇÕES DO HISTOGRAMA LBPH
============================================================
Definição da grade de blocos para extração dos histogramas.
*/
#define GRID_X 5               // 5 colunas de blocos
#define GRID_Y 5               // 5 linhas de blocos
#define NUM_BLOCOS (GRID_X * GRID_Y) // Total: 25 blocos
#define BINS_LBP 256           // Cada padrão LBP varia de 0 a 255
#define TAMANHO_VETOR_LBPH (NUM_BLOCOS * BINS_LBP) // 25 * 256 = 6400 elementos

/*
============================================================
FUNÇÃO PARA CALCULAR A SOMA DE UM BLOCO USANDO A IMAGEM INTEGRAL
============================================================
*/
int somaBloco(int *integral, int larguraIntegral, int x, int y, int tamanho) {
    int x1 = x;
    int y1 = y;
    int x2 = x + tamanho;
    int y2 = y + tamanho;

    return integral[y2 * larguraIntegral + x2]
         - integral[y1 * larguraIntegral + x2]
         - integral[y2 * larguraIntegral + x1]
         + integral[y1 * larguraIntegral + x1];
}

/*
============================================================
FUNÇÃO PARA LER JPEG
============================================================
*/
uint8_t *lerJPEG(const char *nomeArquivo, int *largura, int *altura) {
    FILE *arquivo = fopen(nomeArquivo, "rb");

    if (arquivo == NULL) {
        printf("Erro ao abrir o JPEG.\n");
        return NULL;
    }

    struct jpeg_decompress_struct cinfo;
    struct jpeg_error_mgr jerr;

    cinfo.err = jpeg_std_error(&jerr);
    jpeg_create_decompress(&cinfo);
    jpeg_stdio_src(&cinfo, arquivo);
    jpeg_read_header(&cinfo, TRUE);

    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);

    *largura = cinfo.output_width;
    *altura = cinfo.output_height;
    int canais = cinfo.output_components;

    printf("JPEG carregado:\n");
    printf("Largura: %d\n", *largura);
    printf("Altura: %d\n", *altura);
    printf("Canais: %d\n", canais);

    uint8_t *imagem = malloc((*largura) * (*altura) * sizeof(uint8_t));

    if (imagem == NULL) {
        printf("Erro ao alocar memoria para imagem.\n");
        jpeg_finish_decompress(&cinfo);
        jpeg_destroy_decompress(&cinfo);
        fclose(arquivo);
        return NULL;
    }

    while (cinfo.output_scanline < cinfo.output_height) {
        uint8_t *linha = malloc((*largura) * canais * sizeof(uint8_t));

        if (linha == NULL) {
            printf("Erro ao alocar linha.\n");
            free(imagem);
            jpeg_finish_decompress(&cinfo);
            jpeg_destroy_decompress(&cinfo);
            fclose(arquivo);
            return NULL;
        }

        JSAMPROW linhaPointer = linha;
        jpeg_read_scanlines(&cinfo, &linhaPointer, 1);

        int y = cinfo.output_scanline - 1;

        for (int x = 0; x < *largura; x++) {
            uint8_t vermelho = linha[x * canais + 0];
            uint8_t verde    = linha[x * canais + 1];
            uint8_t azul     = linha[x * canais + 2];

            uint8_t cinza = (uint8_t)(0.299 * vermelho + 0.587 * verde + 0.114 * azul);
            imagem[y * (*largura) + x] = cinza;
        }

        free(linha);
    }

    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    fclose(arquivo);

    return imagem;
}

/*
============================================================
FUNÇÃO PARA EXTRAIR O HISTOGRAMA CONCATENADO E NORMALIZADO LBPH
============================================================
Calcula o histograma por bloco e divide cada bin pela soma total
de pixels daquele bloco (Normalização L1).
============================================================
*/
void calcularHistogramaLBPHNormalizado(
    uint8_t *imagemLBP,
    int largura,
    int altura,
    double *vetorLBPH
) {
    for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) {
        vetorLBPH[i] = 0.0;
    }

    int larguraBloco = largura / GRID_X;
    int alturaBloco = altura / GRID_Y;

    for (int gy = 0; gy < GRID_Y; gy++) {
        for (int gx = 0; gx < GRID_X; gx++) {

            int indiceBloco = gy * GRID_X + gx;
            int offsetHistograma = indiceBloco * BINS_LBP;

            int xInicio = gx * larguraBloco;
            int xFim = (gx == GRID_X - 1) ? largura : (gx + 1) * larguraBloco;

            int yInicio = gy * alturaBloco;
            int yFim = (gy == GRID_Y - 1) ? altura : (gy + 1) * alturaBloco;

            int totalPixelsBloco = 0;

            // 1. Acumula contagem bruta do histograma no bloco
            for (int y = yInicio; y < yFim; y++) {
                for (int x = xInicio; x < xFim; x++) {
                    uint8_t codigoLBP = imagemLBP[y * largura + x];
                    vetorLBPH[offsetHistograma + codigoLBP] += 1.0;
                    totalPixelsBloco++;
                }
            }

            // 2. Normalização L1 (Frequência relativa de cada bin no bloco)
            if (totalPixelsBloco > 0) {
                for (int bin = 0; bin < BINS_LBP; bin++) {
                    vetorLBPH[offsetHistograma + bin] /= (double)totalPixelsBloco;
                }
            }
        }
    }
}

/*
============================================================
EXTRAÇÃO DO RÓTULO A PARTIR DO NOME DO ARQUIVO
============================================================
*/
void extrair_rotulo(const char *nomeArquivo, char *rotulo) {
    char temp[256];
    strcpy(temp, nomeArquivo);

    // Remove caminhos de pasta (se houver) para pegar só o nome do arquivo
    char *baseName = strrchr(temp, '/');
    if (!baseName) baseName = strrchr(temp, '\\');
    if (baseName) baseName++;
    else baseName = temp;

    // Encontra o marcador de data "_202" (ano 202X) e corta a string ali
    char *dateMarker = strstr(baseName, "_202");
    if (dateMarker) {
        *dateMarker = '\0'; 
    } else {
        // Se não tiver data, corta no .jpg
        char *ext = strstr(baseName, ".jpg");
        if (ext) *ext = '\0';
    }

    // Converter tudo para minúsculo e IGNORAR NÚMEROS (ex: iara1 vira iara)
    int j = 0;
    for (int i = 0; baseName[i] != '\0'; i++) {
        if (!isdigit(baseName[i])) {
            rotulo[j++] = tolower(baseName[i]);
        }
    }
    rotulo[j] = '\0';
}

/*
============================================================
MAIN - MODO DE PROCESSAMENTO EM LOTE (BATCH)
============================================================
*/
int main() {
    printf("Iniciando geracao do banco de dados normalizado (CSV)...\n");

    // Abre a lista de imagens para ler
    FILE *lista = fopen("lista_imagens.txt", "r");
    if (!lista) {
        printf("Erro: Arquivo 'lista_imagens.txt' nao encontrado!\n");
        return 1;
    }

    // Abre o arquivo CSV para gravar os resultados
    FILE *csv = fopen("assinaturas.csv", "w");
    if (!csv) {
        printf("Erro ao criar 'assinaturas.csv'.\n");
        fclose(lista);
        return 1;
    }

    // Escreve o cabeçalho do CSV (Rotulo, Bin0, Bin1, ..., Bin6399)
    fprintf(csv, "rotulo");
    for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) {
        fprintf(csv, ",bin%d", i);
    }
    fprintf(csv, "\n");

    char linha_arquivo[512];
    int contador_fotos = 0;

    // Aloca o vetor do histograma como double (para suportar valores decimais normalizados)
    double *vetorLBPH = malloc(TAMANHO_VETOR_LBPH * sizeof(double));
    if (!vetorLBPH) {
        printf("Erro ao alocar memoria para o vetor LBPH.\n");
        fclose(lista);
        fclose(csv);
        return 1;
    }

    // LÊ CADA LINHA DO ARQUIVO DE TEXTO
    while (fgets(linha_arquivo, sizeof(linha_arquivo), lista)) {
        // Remove quebras de linha (\n ou \r)
        linha_arquivo[strcspn(linha_arquivo, "\r\n")] = '\0';
        
        if (strlen(linha_arquivo) < 4) continue; // Pula linhas vazias

        // Extrai o nome da pessoa
        char rotulo[256];
        extrair_rotulo(linha_arquivo, rotulo);

        printf("Processando [%s]: %s\n", rotulo, linha_arquivo);

        // 1. Ler JPEG
        int largura, altura;
        uint8_t *imagemOriginal = lerJPEG(linha_arquivo, &largura, &altura);
        if (imagemOriginal == NULL) {
            printf(" -> Falha ao ler a imagem. Pulando...\n");
            continue;
        }

        // 2. Criar Imagem Integral
        int larguraIntegral = largura + 1;
        int alturaIntegral  = altura + 1;
        int *integral = calloc(larguraIntegral * alturaIntegral, sizeof(int));

        for (int y = 1; y <= altura; y++) {
            for (int x = 1; x <= largura; x++) {
                int pixel = imagemOriginal[(y - 1) * largura + (x - 1)];
                integral[y * larguraIntegral + x] = pixel
                    + integral[(y - 1) * larguraIntegral + x]
                    + integral[y * larguraIntegral + (x - 1)]
                    - integral[(y - 1) * larguraIntegral + (x - 1)];
            }
        }

        // 3. MB-LBP
        int bloco = BLOCO;
        int tamanhoRegiao = 3 * bloco;
        uint8_t *resultado = calloc(largura * altura, sizeof(uint8_t));

        int dx[8] = {0, 1, 2, 2, 2, 1, 0, 0};
        int dy[8] = {0, 0, 0, 1, 2, 2, 2, 1};

        for (int y = 0; y <= altura - tamanhoRegiao; y++) {
            for (int x = 0; x <= largura - tamanhoRegiao; x++) {
                int centroX = x + bloco;
                int centroY = y + bloco;
                int somaCentro = somaBloco(integral, larguraIntegral, centroX, centroY, bloco);

                uint8_t codigo = 0;
                for (int i = 0; i < 8; i++) {
                    int vizinhoX = x + dx[i] * bloco;
                    int vizinhoY = y + dy[i] * bloco;
                    int somaVizinho = somaBloco(integral, larguraIntegral, vizinhoX, vizinhoY, bloco);
                    if (somaVizinho >= somaCentro) {
                        codigo |= (1 << i);
                    }
                }

                int saidaX = x + tamanhoRegiao / 2;
                int saidaY = y + tamanhoRegiao / 2;
                resultado[saidaY * largura + saidaX] = codigo;
            }
        }

        // 4. Calcular Histograma LBPH Normalizado
        calcularHistogramaLBPHNormalizado(resultado, largura, altura, vetorLBPH);

        // 5. Salvar a assinatura normalizada da pessoa no CSV com precisao decimal
        fprintf(csv, "%s", rotulo);
        for (int i = 0; i < TAMANHO_VETOR_LBPH; i++) {
            fprintf(csv, ",%.6f", vetorLBPH[i]);
        }
        fprintf(csv, "\n");

        // Liberar memória da foto atual
        free(imagemOriginal);
        free(integral);
        free(resultado);
        
        contador_fotos++;
    }

    // Fecha arquivos e libera memória final
    fclose(lista);
    fclose(csv);
    free(vetorLBPH);

    printf("\n==========================================\n");
    printf("BASE DE DADOS NORMALIZADA GERADA COM SUCESSO!\n");
    printf("Total de fotos processadas: %d\n", contador_fotos);
    printf("Arquivo gerado: assinaturas.csv\n");
    printf("==========================================\n");

    return 0;
}