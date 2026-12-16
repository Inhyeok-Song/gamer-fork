#include "GAMER.h"

#if ( MODEL == HYDRO  &&  EOS == EOS_HELMHOLTZ )


void Helm_eos_FreeTable();
#ifdef GPU
void CUAPI_MemFree_HelmholtzEoS();
#endif




//-------------------------------------------------------------------------------------------------------
// Function    :  EoS_End_Helmholtz
// Description :  Free the resources used by the Helmholtz EoS routines
//
// Note        :  1. Invoked by EoS_End()
//                   --> Linked to the function pointer "EoS_End_Ptr"
//
// Parameter   :  None
//
// Return      :  None
//-------------------------------------------------------------------------------------------------------
void EoS_End_Helmholtz()
{

// CPU memory
   Helm_eos_FreeTable();


// GPU memory
#  ifdef GPU
   CUAPI_MemFree_HelmholtzEoS();
#  endif

} // FUNCTION : EoS_End_Helmholtz



#endif // #if ( MODEL == HYDRO  &&  EOS == EOS_HELMHOLTZ )
