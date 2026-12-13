---
date : 2026-12-13
title : Triton coding for faster Kernel      
tags : ['triton' ,'ML' , 'Kernel' , 'GPU']
---


## Triton language

Thread : GPU thread 
Warps : Group of threads i.e. 32 threads together make up a warp
`tl.arange()` : this defines no. of threads that we have to spawn from a kernel



```python
@triton.jit
def copy_kernel(X, Y, N,
                stride_xm, stride_xd,
                stride_ym, stride_yd,
                BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
                
               pid = tl.program_id(0)
               rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
               cols = tl.arange(0 , BLOCK_D)
               
               row_mask = rows < N # row-mask
               
               ptrs = rows[:,None] * stride_xm  + cols[None, :] * stride_xd
               
               x = tl.load(X+ptrs , mask = row_mask[:,None])
               y = tl.load(Y+ptrs, mask = row_mask[:,None])
               
               output_ptr = x
               tl.store(output_ptr + offs_m , y, mask = row_mask) 
```


```python
#noqa:ruff
import triton
import triton.language as tl 

@triton.jit
def softmax_stats_kernel(S, M_out, L_out, M, N,
                         stride_sm, stride_sn,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)   # vector init
        l_i = tl.full([BLOCK_M], 0.0, tl.float32)
        
        for start_n in range(0 , N, BLOCK_N): 
            offs_n = start_n + tl.arange(0, BLOCK_N)
            ptrs = S + rows[:, None] * stride_sm + offs_n[None, :] * stride_sn # so to get correct block in a grid as grid shape can be of gn x gm something like that 
            # mask = ptrs < N # comparing pointers here for making a mask is tough approach 
            mask = (rows[:, None] < M) & (offs_n[None, :] < N)
            s = tl.load(ptrs, mask = mask , other=float("-inf")) # block_m x block_n
            
            m_new = tl.maximum(m_i , tl.max(s, axis =1)) # max per row , (Block_m) 
            l_new = l_i * tl.exp(m_i - m_new) + tl.sum(tl.exp(s - m_new[: , None]), axis=1)
            
            m_i = tl.cast(m_new , dtype = tl.float16) 
            l_i = tl.cast(l_new , dtype = tl.float16) 
            
        m_out_ptr = M_out + rows # (BLOCK_M,)
        l_out_ptr = L_out + rows # (BLOCK_M,)
         
        tl.store(m_out_ptr , m_i , mask = (rows<M))
        tl.store(l_out_ptr , l_i , mask = (rows<M))
        
```



### Flash attn kernel 


