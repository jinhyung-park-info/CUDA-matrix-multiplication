#include <stdio.h>
#include <iostream>
#include <chrono>
#include <assert.h>
#include "matmul.h"

void allocateDeviceMemory(void** M, int size) {
  cudaError_t err = cudaMalloc(M, size);
  assert(err==cudaSuccess);
}

void deallocateDeviceMemory(void* M) {
  cudaError_t err = cudaFree(M);
  assert(err==cudaSuccess);
}

void matmul_ref(const int* const matrixA, const int* const matrixB, int* const matrixC, const int n) {
  // You can assume matrixC is initialized with zero
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      for (int k = 0; k < n; k++)
        matrixC[i * n + j] += matrixA[i * n + k] * matrixB[k * n + j];
}


__global__ void MatrixMulKernel(const int* const matrixA, const int* const matrixB, int* const matrixC, const int width, int TILE_WIDTH) {

    __shared__ int subTileA[TILE_WIDTH][TILE_WIDTH];
    __shared__ int subTileB[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;
    int sum = 0;

    //if (by * TILE_WIDTH + TILE_WIDTH >= width) {
    //	row = width - TILE_WIDTH + ty;
    //}

    //if (bx * TILE_WIDTH + TILE_WIDTH >= width) {
    //	col = width - TILE_WIDTH + tx;
    //}

    //int bound = 0;
    
    //if (width % TILE_WIDTH) {
	//    bound = width / TILE_WIDTH + 1;
    //} else {
    //    bound = width / TILE_WIDTH;
    //}

    for (int m = 0; m < width/TILE_WIDTH; ++m) {
    	subTileA[ty][tx] = matrixA[row * width + m * TILE_WIDTH + tx];
    	subTileB[ty][tx] = matrixB[(m * TILE_WIDTH + ty) * width + col];
    	__syncthreads();

	    for (int k = 0; k < TILE_WIDTH; ++k) {
    		sum += subTileA[ty][k] * subTileB[k][tx];
	    }
    	__syncthreads();

    }

    matrixC[row * width + col] = sum;

}

int get_tile_width(int n) {
    
    if (n % 32 == 0) {
        return 32;
    } else if (n % 16 == 0) {
        return 16;
    } else if (n % 8 == 0) {
        return 8;
    } else if (n % 4 == 0) {
        return 4;
    } else if (n % 2 == 0) {
        return 2;
    } else {
        return 1;
    }

}


void matmul_optimized(const int* const matrixA, const int* const matrixB, int* const matrixC, const int* const d_A, const int* const d_B, int* const d_C, const int n) {

    int size = n * n * sizeof(int);
    int TILE_WIDTH = get_tile_width(n);

    cudaMemcpy((void *)d_A, matrixA, size, cudaMemcpyHostToDevice);
    cudaMemcpy((void *)d_B, matrixB, size, cudaMemcpyHostToDevice);

    //int num_cells;
    //if (n % TILE_WIDTH) {
    //    num_cells = n / TILE_WIDTH + 1;
    //} else {
    //    num_cells = n / TILE_WIDTH;
    //}

    dim3 dimGrid(n/TILE_WIDTH, n/TILE_WIDTH, 1);
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH, 1);

    MatrixMulKernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, n, TILE_WIDTH);
    cudaMemcpy(matrixC, d_C, size, cudaMemcpyDeviceToHost);

}
