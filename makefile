# make        -> compila tudo      |  make clean -> apaga binários
# Sem libjpeg:  make JPEG=
CXX=g++
CC=gcc
JPEG=-ljpeg
CV=$(shell pkg-config --cflags --libs opencv4)
FLAGS=-O2 -Wno-unused-function

all: lbph_n reconhecimento_n kmeans_n avaliar camera

lbph_n: lbph_n.c lbph_comum.h
	$(CC) $(FLAGS) lbph_n.c -o $@ $(JPEG) -lm
reconhecimento_n: reconhecimento_n.c lbph_comum.h
	$(CC) $(FLAGS) reconhecimento_n.c -o $@ $(JPEG) -lm
kmeans_n: kmeans_n.c lbph_comum.h
	$(CC) $(FLAGS) kmeans_n.c -o $@ -lm
avaliar: avaliar.c lbph_comum.h
	$(CC) $(FLAGS) -DLBPH_SEM_JPEG avaliar.c -o $@ -lm
camera: camera.cpp lbph_comum.h
	$(CXX) -std=c++17 $(FLAGS) camera.cpp -o $@ $(CV)
clean:
	rm -f lbph_n reconhecimento_n kmeans_n avaliar camera