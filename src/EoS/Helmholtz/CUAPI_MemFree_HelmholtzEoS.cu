#include "CUAPI.h"
#include "CUFLU.h"
#include "HelmholtzEoS.h"

#if ( defined GPU  &&  MODEL == HYDRO  &&  EOS == EOS_HELMHOLTZ )


extern void *d_EoS_Table[EOS_NTABLE_MAX];




//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_MemFree_HelmholtzEoS
// Description :  Free the GPU memory of the Helmholtz EoS
//
// Note        :  1. Invoked by EoS_End_Helmholtz()
//
// Parameter   :  None
//
// Return      :  None
//-------------------------------------------------------------------------------------------------------
void CUAPI_MemFree_HelmholtzEoS()
{

   for (int t=0; t<HELM_TABLE_NPTR; t++)
   {
      if ( d_EoS_Table[t] != NULL ) {  CUDA_CHECK_ERROR(  cudaFree( d_EoS_Table[t])  );  d_EoS_Table[t] = NULL;  }
   }

} // FUNCTION : CUAPI_MemFree_HelmholtzEoS



#endif // #if ( defined GPU  &&  MODEL == HYDRO  &&  EOS == EOS_HELMHOLTZ )
