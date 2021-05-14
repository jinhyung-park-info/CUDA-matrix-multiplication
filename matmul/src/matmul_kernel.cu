#include <stdio.h>
#include <iostream>
#include <chrono>
#include <assert.h>
#include "matmul.h"
using namespace std;

void allocateDeviceMemory(void** M, int size)
{
  cudaError_t err = cudaMalloc(M, size);
  assert(err==cudaSuccess);
}

void deallocateDeviceMemory(void* M)
{
  cudaError_t err = cudaFree(M);
  assert(err==cudaSuccess);
}

void matmul_ref(const int* const matrixA, const int* const matrixB,
                int* const matrixC, const int n) {
  // You can assume matrixC is initialized with zero
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      for (int k = 0; k < n; k++)
        matrixC[i * n + j] += matrixA[i * n + k] * matrixB[k * n + j];
}

void matmul_optimized(const int* const matrixA, const int* const matrixB,
                      int* const matrixC, const int* const d_A, const int* const d_B,  int* const d_C, const int n) {
    
    int TILE_WIDTH = 32;

    __shared__ float subTileA[TILE_WIDTH][TIlE_WIDTH];
  	__shared__ float subTileB[TILE_WIDTH][TIlE_WIDTH];
     
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int Row = by * TILE_WIDTH + ty;
    int Col = bx * TILE_WIDTH + tx;
    float Pvalue = 0;

    for (int m = 0; m < n/TIlE_WIDTH; ++m) {
    	subTileA[ty][tx] = A[Row * n + m * TILE_WIDTH + tx];
    	subTileB[ty][tx] = B[(m*TILE_WIDTH + ty) * n + Col];
    	__syncthreads();

    	// Compute phase
    	for (int k = 0; k < TILE_WIDTH; ++k) {
    		Pvalue += subTileA[ty][k] * subTileB[k][tx];
    	}
    	__syncthreads();

    }

    C[Row * n + Col] = Pvalue;
  
}