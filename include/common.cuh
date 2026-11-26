#pragma once
#include<cuda_runtime.h>

#include<algorithm>
#include<cstdint>
#include<cstdio>
#include<cstdlib>
#include<functional>
#include<vector>

#define CUDA_CHECK(call){
    do{
        cudaError_t err = (call)
        if(err_ != cudaSuccess){
            fprintf(stderr,"CUDA error: %s\n at %s:%d\n in :%s\n",)
        }
    }
}