#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TAMANHO_VETOR 6400
#define BINS_LBP 256
#define NUM_BLOCOS 25
#define MAX_PESSOAS 50

typedef struct {
    char rotulo[256];
    double vetor_soma[TAMANHO_VETOR];
    int num_amostras;
} Centroide;

/*
============================================================
FUNÇÃO PARA NORMALIZAR O CENTRÓIDE POR BLOCO (L1-NORM)
============================================================
Garante que a soma dos bins em cada um dos 25 blocos
seja exatamente igual a 1.0 no perfil medio final.
============================================================
*/
void normalizar_centroide_por_bloco(double *vetor) {
    for (int bloco = 0; bloco < NUM_BLOCOS; bloco++) {
        int offset = bloco * BINS_LBP;
        double soma_bloco = 0.0;

        // 1. Calcula a soma do bloco no centroide medio
        for (int bin = 0; bin < BINS_LBP; bin++) {
            soma_bloco += vetor[offset + bin];
        }

        // 2. Normaliza os 256 bins do bloco atual
        if (soma_bloco > 0.0) {
            for (int bin = 0; bin < BINS_LBP; bin++) {
                vetor[offset + bin] /= soma_bloco;
            }
        }
    }
}

int main() {
    FILE *ficheiro_entrada = fopen("assinaturas.csv", "r");
    if (!ficheiro_entrada) {
        printf("Erro: Ficheiro 'assinaturas.csv' nao encontrado!\n");
        return 1;
    }

    Centroide pessoas[MAX_PESSOAS];
    int total_pessoas_distintas = 0;

    // Inicia a estrutura com zeros
    for (int i = 0; i < MAX_PESSOAS; i++) {
        pessoas[i].rotulo[0] = '\0';
        pessoas[i].num_amostras = 0;
        for (int j = 0; j < TAMANHO_VETOR; j++) {
            pessoas[i].vetor_soma[j] = 0.0;
        }
    }

    // Buffer suficiente para ler a linha com valores decimais normalizados (6400 * ~8 chars)
    char *linha = malloc(65536 * sizeof(char)); 
    if (!linha) {
        printf("Erro ao alocar memoria para a leitura.\n");
        fclose(ficheiro_entrada);
        return 1;
    }

    printf("A processar e a agrupar assinaturas normalizadas...\n");

    // Ignora a primeira linha (cabecalho)
    if (fgets(linha, 65536, ficheiro_entrada) == NULL) {
        printf("Ficheiro vazio.\n");
        free(linha);
        fclose(ficheiro_entrada);
        return 1;
    }

    // Le as linhas de dados
    while (fgets(linha, 65536, ficheiro_entrada)) {
        linha[strcspn(linha, "\r\n")] = '\0'; // Remove quebra de linha
        
        if (strlen(linha) < 10) continue;

        // O strtok separa a string por virgulas
        char *token = strtok(linha, ",");
        if (!token) continue;

        char rotulo_atual[256];
        strcpy(rotulo_atual, token);

        // Procura se essa pessoa ja existe no array
        int indice = -1;
        for (int i = 0; i < total_pessoas_distintas; i++) {
            if (strcmp(pessoas[i].rotulo, rotulo_atual) == 0) {
                indice = i;
                break;
            }
        }

        // Se nao existir, regista uma nova pessoa
        if (indice == -1) {
            indice = total_pessoas_distintas;
            strcpy(pessoas[indice].rotulo, rotulo_atual);
            total_pessoas_distintas++;
        }

        // Le os 6400 valores normalizados e soma no vetor da pessoa correspondente
        for (int j = 0; j < TAMANHO_VETOR; j++) {
            token = strtok(NULL, ",");
            if (token) {
                pessoas[indice].vetor_soma[j] += atof(token);
            }
        }
        pessoas[indice].num_amostras++;
    }

    fclose(ficheiro_entrada);
    free(linha);

    // ========================================================
    // CALCULAR AS MÉDIAS, NORMALIZAR E SALVAR OS CENTRÓIDES
    // ========================================================
    FILE *ficheiro_saida = fopen("centroides.csv", "w");
    if (!ficheiro_saida) {
        printf("Erro ao criar 'centroides.csv'.\n");
        return 1;
    }

    // Escreve o cabecalho
    fprintf(ficheiro_saida, "rotulo");
    for (int i = 0; i < TAMANHO_VETOR; i++) {
        fprintf(ficheiro_saida, ",bin%d", i);
    }
    fprintf(ficheiro_saida, "\n");

    printf("\n--- Perfis de Treino Normalizados Gerados ---\n");
    for (int i = 0; i < total_pessoas_distintas; i++) {
        printf("Pessoa: %s (Agrupadas %d amostras)\n", pessoas[i].rotulo, pessoas[i].num_amostras);
        
        // 1. Calcula a media de cada bin do centroide
        double centroide_medio[TAMANHO_VETOR];
        for (int j = 0; j < TAMANHO_VETOR; j++) {
            centroide_medio[j] = pessoas[i].vetor_soma[j] / pessoas[i].num_amostras;
        }

        // 2. Aplica a normalização para garantir consistência perfeita em cada bloco
        normalizar_centroide_por_bloco(centroide_medio);

        // 3. Grava o perfil no CSV de saída
        fprintf(ficheiro_saida, "%s", pessoas[i].rotulo);
        for (int j = 0; j < TAMANHO_VETOR; j++) {
            fprintf(ficheiro_saida, ",%.6f", centroide_medio[j]);
        }
        fprintf(ficheiro_saida, "\n");
    }

    fclose(ficheiro_saida);

    printf("==========================================\n");
    printf("TREINO E NORMALIZACAO CONCLUIDOS COM SUCESSO!\n");
    printf("Ficheiro guardado: centroides.csv\n");
    printf("==========================================\n");

    return 0;
}