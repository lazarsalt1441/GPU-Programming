#include<iostream>
#include<cstdio>
#include<cstdlib>
#include<sys/time.h>
#include<cuda.h>
using namespace std;

#define TILE_SIZE 16


__global__ void multiply_matrix(int *matrixA, int *matrixB, int *matrixC, int p, int q, int s){
	// in shared memory, but tilewise, initially lets not care about the tile
	int y=blockIdx.y*blockDim.y+threadIdx.y;
	int x=blockIdx.x*blockDim.x+threadIdx.x;

	__shared__ int a[TILE_SIZE][TILE_SIZE];
	__shared__ int b[TILE_SIZE][TILE_SIZE];

	//first write what is in a kernel, then we'll figure out the rest hopefully
	int value=0;
	for(int i=0;i<(q+TILE_SIZE-1)/TILE_SIZE;i++){
		if(y<p && i*TILE_SIZE+threadIdx.x<q) a[threadIdx.y][threadIdx.x]=matrixA[y*q + i*TILE_SIZE+threadIdx.x];
		else a[threadIdx.y][threadIdx.x]=0;

		if(x<s && (i*TILE_SIZE+threadIdx.y)<q) b[threadIdx.y][threadIdx.x]=matrixB[x + (i*TILE_SIZE+threadIdx.y)*s];
		else b[threadIdx.y][threadIdx.x]=0;

		__syncthreads();

		for(int j=0;j<TILE_SIZE;j++){
			value+=a[threadIdx.y][j]*b[j][threadIdx.x];
		}
		__syncthreads();
	}

	if(y<p && x<s) matrixC[y*s+x]=value;
	
}

__global__ void add_matrix(int *matrixA, int *matrixB, int *matrixC,int p, int q){
	//no point of shared memory here
	int y=blockIdx.y*blockDim.y+threadIdx.y;
	int x=blockIdx.x*blockDim.x+threadIdx.x;
	if(y<p && x<q){
		matrixC[y*q+x]=matrixA[y*q+x]+matrixB[y*q+x];
	}
	
}

__global__ void transpose(int *matrixA, int *matrixB, int p, int q){
	//smart transpose lol 
	__shared__ int a[TILE_SIZE][TILE_SIZE+1];
	int x=threadIdx.x+TILE_SIZE*blockIdx.x;
	int y=threadIdx.y+TILE_SIZE*blockIdx.y;

	if(x<q && y<p){
		a[threadIdx.y][threadIdx.x]=matrixA[y*q+x];
	}
	else{
		a[threadIdx.y][threadIdx.x]=0;
	}
	__syncthreads();

	int transposed_x=TILE_SIZE*blockIdx.y+threadIdx.x;
	int transposed_y=TILE_SIZE*blockIdx.x+threadIdx.y;

	if(transposed_x<p && transposed_y<q){
		matrixB[transposed_y*p+transposed_x]=a[threadIdx.x][threadIdx.y];	
	}

	
}



// function to compute the output matrix
void compute(int p, int q, int r, int *h_matrixA, int *h_matrixB,
	         int *h_matrixC, int *h_matrixD, int *h_matrixE){
	// Device variables declarations...
	int *d_matrixA, *d_matrixB, *d_matrixC, *d_matrixD, *d_matrixE, *d_matrixA_T,*d_matrixD_T, *ans_1,*ans_2;

	// allocate memory...
	cudaMalloc(&d_matrixA, q * p * sizeof(int));
	cudaMalloc(&d_matrixB, q * r * sizeof(int));
	cudaMalloc(&d_matrixC, p * q * sizeof(int));
	cudaMalloc(&d_matrixD, r * q * sizeof(int));
	cudaMalloc(&d_matrixE, p * r * sizeof(int));
	cudaMalloc(&d_matrixA_T, p * q * sizeof(int));
	cudaMalloc(&d_matrixD_T, q * r * sizeof(int));
	cudaMalloc(&ans_1, p * r * sizeof(int));
	cudaMalloc(&ans_2, p * r * sizeof(int));

	// copy the values...
	cudaMemcpy(d_matrixA, h_matrixA, q * p * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(d_matrixB, h_matrixB, q * r * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(d_matrixC, h_matrixC, p * q * sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(d_matrixD, h_matrixD, r * q * sizeof(int), cudaMemcpyHostToDevice);

	/* ****************************************************************** */
	/* Write your code here */
	/* Configure and launch kernels */
	dim3 blocksA((p + TILE_SIZE - 1) / TILE_SIZE,(q + TILE_SIZE - 1) / TILE_SIZE);

	dim3 blocksD((q + TILE_SIZE - 1) / TILE_SIZE,(r + TILE_SIZE - 1) / TILE_SIZE);


	dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
	dim3 blocksForE((r + TILE_SIZE - 1) / TILE_SIZE, (p + TILE_SIZE - 1) / TILE_SIZE);

	transpose<<<blocksA,threadsPerBlock>>>(d_matrixA,d_matrixA_T,q,p);
	transpose<<<blocksD,threadsPerBlock>>>(d_matrixD,d_matrixD_T,r,q);


	multiply_matrix<<<blocksForE,threadsPerBlock>>>(d_matrixA_T,d_matrixB,ans_1,p,q,r);
	multiply_matrix<<<blocksForE,threadsPerBlock>>>(d_matrixC,d_matrixD_T,ans_2,p,q,r);
	add_matrix<<<blocksForE,threadsPerBlock>>>(ans_1,ans_2,d_matrixE,p,r);




	/* ****************************************************************** */

	// copy the result back...
	cudaMemcpy(h_matrixE, d_matrixE, p * r * sizeof(int), cudaMemcpyDeviceToHost);

	// deallocate the memory...
	cudaFree(d_matrixA);
	cudaFree(d_matrixB);
	cudaFree(d_matrixC);
	cudaFree(d_matrixD);
	cudaFree(d_matrixE);
	cudaFree(d_matrixA_T);
	cudaFree(d_matrixD_T);
	cudaFree(ans_1);
	cudaFree(ans_2);
}

// function to read the input matrices from the input file
void readMatrix(FILE *inputFilePtr, int *matrix, int rows, int cols) {
	for(int i=0; i<rows; i++) {
		for(int j=0; j<cols; j++) {
			fscanf(inputFilePtr, "%d", &matrix[i*cols+j]);
		}
	}
}

// function to write the output matrix into the output file
void writeMatrix(FILE *outputFilePtr, int *matrix, int rows, int cols) {
	for(int i=0; i<rows; i++) {
		for(int j=0; j<cols; j++) {
			fprintf(outputFilePtr, "%d ", matrix[i*cols+j]);
		}
		fprintf(outputFilePtr, "\n");
	}
}



int main(int argc, char **argv) {
	// variable declarations
	int p, q, r;
	int *matrixA, *matrixB, *matrixC, *matrixD, *matrixE;
	struct timeval t1, t2;
	double seconds, microSeconds;

	// get file names from command line
	char *inputFileName = argv[1];
	char *outputFileName = argv[2];

	// file pointers
	FILE *inputFilePtr, *outputFilePtr;

    inputFilePtr = fopen(inputFileName, "r");
	if(inputFilePtr == NULL) {
	    printf("Failed to open the input file.!!\n");
		return 0;
	}

	// read input values
	fscanf(inputFilePtr, "%d %d %d", &p, &q, &r);

	// allocate memory and read input matrices
	matrixA = (int*) malloc(q * p * sizeof(int));
	matrixB = (int*) malloc(q * r * sizeof(int));
	matrixC = (int*) malloc(p * q * sizeof(int));
	matrixD = (int*) malloc(r * q * sizeof(int));
	readMatrix(inputFilePtr, matrixA, q, p);
	readMatrix(inputFilePtr, matrixB, q, r);
	readMatrix(inputFilePtr, matrixC, p, q);
	readMatrix(inputFilePtr, matrixD, r, q);

	// allocate memory for output matrix
	matrixE = (int*) malloc(p * r * sizeof(int));

	// call the compute function
	gettimeofday(&t1, NULL);
	compute(p, q, r, matrixA, matrixB, matrixC, matrixD, matrixE);
	cudaDeviceSynchronize();
	gettimeofday(&t2, NULL);

	// print the time taken by the compute function
	seconds = t2.tv_sec - t1.tv_sec;
	microSeconds = t2.tv_usec - t1.tv_usec;
	printf("Time taken (ms): %.3f\n", 1000*seconds + microSeconds/1000);

	// store the result into the output file
	outputFilePtr = fopen(outputFileName, "w");
	writeMatrix(outputFilePtr, matrixE, p, r);

	// close files
	fclose(inputFilePtr);
	fclose(outputFilePtr);

	// deallocate memory
	free(matrixA);
	free(matrixB);
	free(matrixC);
	free(matrixD);
	free(matrixE);

	return 0;
}
