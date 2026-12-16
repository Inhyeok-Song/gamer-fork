#include "CUAPI.h"
#include "CUFLU.h"
#include "HelmholtzEoS.h"

#if ( defined GPU  &&  MODEL == HYDRO  &&  EOS == EOS_HELMHOLTZ )


extern int g_helm_imax;
extern int g_helm_jmax;

extern void *d_EoS_Table[EOS_NTABLE_MAX];




//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_PassHelmholtzEoSTable2GPU
// Description :  Allocate GPU memory and transfer data to GPU for the Helmholtz EoS
//
// Note        :  1. Must be invoked BEFORE calling CUAPI_SetConstMemory() to correctly set the
//                   constant-memory pointer array c_EoS_Table[]
//
// Parameter   :  None
//
// Return      :  d_EoS_Table[]
//-------------------------------------------------------------------------------------------------------
void CUAPI_PassHelmholtzEoSTable2GPU()
{

// set the table size
   long EoS_TableSize[HELM_TABLE_NPTR];

   EoS_TableSize[HELM_TAB_TABLE] = sizeof(double)*g_helm_imax*g_helm_jmax*HELM_TABLE_NVAR;
   EoS_TableSize[HELM_TAB_DD   ] = sizeof(double)*(g_helm_imax-1)*5;
   EoS_TableSize[HELM_TAB_DT   ] = sizeof(double)*(g_helm_jmax-1)*5;
   EoS_TableSize[HELM_TAB_DENS ] = sizeof(double)*g_helm_imax;
   EoS_TableSize[HELM_TAB_TEMP ] = sizeof(double)*g_helm_jmax;

   if ( MPI_Rank == 0 )
   {
      long TotalSize = 0;
      for (int t=0; t<HELM_TABLE_NPTR; t++)  TotalSize += EoS_TableSize[t];

      Aux_Message( stdout, "NOTE : total memory requirement in GPU Helmholtz EoS table = %ld MB\n", TotalSize/(1<<20) );
   }


// allocate GPU memory and transfer tables to GPU
// --> unlike other CPU-GPU data transfer in the code, here we do not allocate page-locked host memory (i.e., cudaHostAlloc())
//     since these tables will be transferred just once
   for (int t=0; t<HELM_TABLE_NPTR; t++)
   {
      CUDA_CHECK_ERROR(  cudaMalloc( (void**) &d_EoS_Table[t], EoS_TableSize[t] )  );
      CUDA_CHECK_ERROR(  cudaMemcpy( d_EoS_Table[t], h_EoS_Table[t], EoS_TableSize[t], cudaMemcpyHostToDevice )  );
   }

} // FUNCTION : CUAPI_PassHelmholtzEoSTable2GPU



#endif // #if ( defined GPU  &&  MODEL == HYDRO  &&  EOS == EOS_HELMHOLTZ )
