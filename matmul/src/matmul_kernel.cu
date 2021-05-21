#include <stdio.h>
#include <iostream>
#include <chrono>
#include <assert.h>
#include "matmul.h"

#define TILE_WIDTH 32 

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


__global__ void MatrixMulKernel(const int* const matrixA, const int* const matrixB, int* const matrixC, const int width) {
    
    __shared__ int subTileA[TILE_WIDTH][TILE_WIDTH];
    __shared__ int subTileB[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;
    int sum = 0;

    // if (by * TILE_WIDTH + TILE_WIDTH > width) {
    //	row = width - TILE_WIDTH + ty;
    //}

    //if (bx * TILE_WIDTH + TILE_WIDTH > width) {
    //	col = width - TILE_WIDTH + tx;
    //}

    //int bound = 0;
    
    //if (width % TILE_WIDTH) {
	//bound = width / TILE_WIDTH + 1;
    //} else {
    //    bound = width / TILE_WIDTH;
    //}

    for (int m = 0; m < (width - 1) / TILE_WIDTH + 1; ++m) {
        if (row < width && m * TILE_WIDTH + tx < width) {
            subTileA[ty][tx] = matrixA[row * width + m * TILE_WIDTH + tx];    
        } else {
            subTileA[ty][tx] = 0;
        }
	    
        if (col < width && m * TILE_WIDTH + ty < width) {
            subTileB[ty][tx] = subTileB[ty][tx] = matrixB[(m * TILE_WIDTH + ty) * width + col];
        } else {
            subTileB[ty][tx] = 0;
        }

    	__syncthreads();

	    for (int k = 0; k < TILE_WIDTH; ++k) {
    		sum += subTileA[ty][k] * subTileB[k][tx];
	    }
    	__syncthreads();

    }

    if (row < width && col < width) {
        matrixC[row * width + col] = sum;
    }

}

void matmul_optimized(const int* const matrixA, const int* const matrixB, int* const matrixC, const int* const d_A, const int* const d_B, int* const d_C, const int n) {

    int size = n * n * sizeof(int);

    cudaMemcpy((void *)d_A, matrixA, size, cudaMemcpyHostToDevice);
    cudaMemcpy((void *)d_B, matrixB, size, cudaMemcpyHostToDevice);

    //int num_cells;
    //if (n % TILE_WIDTH) {
    //    num_cells = n / TILE_WIDTH + 1;
    //} else {
    //    num_cells = n / TILE_WIDTH;
    //}

    dim3 dimGrid((n-1) / TILE_WIDTH + 1, (n-1) / TILE_WIDTH + 1, 1);
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH, 1);

    MatrixMulKernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, n);
    cudaMemcpy(matrixC, d_C, size, cudaMemcpyDeviceToHost);

}
