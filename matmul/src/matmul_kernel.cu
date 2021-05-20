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


__global__ void matrix_mult_kernel(const int* const d_A, const int* const d_B, int* const d_C, const int n) {

    //__shared__ int subTileA[TILE_WIDTH][TILE_WIDTH];
    //__shared__ int subTileB[TILE_WIDTH][TILE_WIDTH];

    //int bx = blockIdx.x;
    //int by = blockIdx.y;
    //int tx = threadIdx.x;
    //int ty = threadIdx.y;

    //int Row = by * TILE_WIDTH + ty;
    //int Col = bx * TILE_WIDTH + tx;
    //int Pvalue = 0;

    //for (int m = 0; m < width/TILE_WIDTH; ++m) {
    //	subTileA[ty][tx] = matrixA[Row * width + m * TILE_WIDTH + tx];
    //	subTileB[ty][tx] = matrixB[(m*TILE_WIDTH + ty) * width + Col];
    //	__syncthreads();

    	// Compute phase
    //	for (int k = 0; k < TILE_WIDTH; ++k) {
    //		Pvalue += subTileA[ty][k] * subTileB[k][tx];
    //	}
    //	__syncthreads();

    //}

    //matrixC[Row * width + Col] = Pvalue;
    float value = 0;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    int k = 0;
    for (k = 0; k < n; ++k) {
	    value += d_A[row * n + k] * d_B[k * n + col];
    }
    d_C[row * n + col] = value;
  
}


void matmul_optimized(const int* const matrixA, const int* const matrixB, int* const matrixC, const int* const d_A, const int* const d_B, int* const d_C, const int n) {
    cudaMemcpy((void *)d_A, matrixA, n*n, cudaMemcpyHostToDevice);
    cudaMemcpy((void *)d_B, matrixB, n*n, cudaMemcpyHostToDevice);

    dim3 dimGrid(n/TILE_WIDTH, n/TILE_WIDTH, 1);
    if (n%TILE_WIDTH) dimGrid.x++;
    if (n%TILE_WIDTH) dimGrid.y++;
    dim3 dimBlock(TILE_WIDTH, TILE_WIDTH, 1);
    
    matrix_mult_kernel<<<dimGrid, dimBlock>>>(d_A, d_B, d_C, n);
    cudaMemcpy(matrixC, d_C, n*n, cudaMemcpyDeviceToHost);

}
