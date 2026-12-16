#include "CUAPI.h"
#include "CUFLU.h"
#include "NuclearEoS.h"
#ifdef HYBRID_EOS
#include "HelmholtzEoS.h"
#endif

#if ( defined GPU  &&  MODEL == HYDRO  &&  EOS == EOS_NUCLEAR )


extern int g_nrho;
extern int g_nye;
extern int g_nrho_mode;
extern int g_nmode;
extern int g_nye_mode;

#if ( NUC_TABLE_MODE == NUC_TABLE_MODE_TEMP )
extern int g_ntemp;
#else
extern int g_neps;
#endif

#ifdef HYBRID_EOS
extern int g_helm_imax;
extern int g_helm_jmax;
extern int g_hyb_off_nye;
extern int g_hyb_off_nsumy;
extern int g_hyb_tab_nrho;
extern int g_hyb_tab_ntemp;
#endif

extern void *d_EoS_Table[EOS_NTABLE_MAX];




//-------------------------------------------------------------------------------------------------------
// Function    :  CUAPI_PassNuclearEoSTable2GPU
// Description :  Allocate GPU memory and transfer data to GPU for the nuclear EoS
//
// Note        :  1. Must be invoked BEFORE calling CUAPI_SetConstMemory() to correctly set the
//                   constant-memory pointer array c_EoS_Table[]
//
// Parameter   :  None
//
// Return      :  d_EoS_Table[]
//-------------------------------------------------------------------------------------------------------
void CUAPI_PassNuclearEoSTable2GPU()
{

// set the table size
   long EoS_TableSize[NUC_TABLE_NPTR];

#  if ( NUC_TABLE_MODE == NUC_TABLE_MODE_TEMP )
   int  n_def_mode = g_ntemp;
#  else
   int  n_def_mode = g_neps;
#  endif

   EoS_TableSize[NUC_TAB_ALL        ] = sizeof(real  )*g_nrho*n_def_mode*g_nye*NUC_TABLE_NVAR;
   EoS_TableSize[NUC_TAB_ALL_MODE   ] = sizeof(real  )*g_nrho_mode*g_nmode*g_nye_mode*3;
   EoS_TableSize[NUC_TAB_RHO        ] = sizeof(real  )*g_nrho;
   EoS_TableSize[NUC_TAB_TORE       ] = sizeof(real  )*n_def_mode;
   EoS_TableSize[NUC_TAB_YE         ] = sizeof(real  )*g_nye;
   EoS_TableSize[NUC_TAB_RHO_MODE   ] = sizeof(real  )*g_nrho_mode;
   EoS_TableSize[NUC_TAB_EORT_MODE  ] = sizeof(real  )*g_nmode;
   EoS_TableSize[NUC_TAB_ENTR_MODE  ] = sizeof(real  )*g_nmode;
   EoS_TableSize[NUC_TAB_PRES_MODE  ] = sizeof(real  )*g_nmode;
   EoS_TableSize[NUC_TAB_YE_MODE    ] = sizeof(real  )*g_nye_mode;
#  ifdef HYBRID_EOS
   EoS_TableSize[NUC_TABLE_HELM     ] = sizeof(double)*g_helm_imax*g_helm_jmax*HELM_TABLE_NVAR;
   EoS_TableSize[NUC_TABLE_HELM_DD  ] = sizeof(double)*(g_helm_imax-1)*5;
   EoS_TableSize[NUC_TABLE_HELM_DT  ] = sizeof(double)*(g_helm_jmax-1)*5;
   EoS_TableSize[NUC_TABLE_HELM_DENS] = sizeof(double)*g_helm_imax;
   EoS_TableSize[NUC_TABLE_HELM_TEMP] = sizeof(double)*g_helm_jmax;
   EoS_TableSize[NUC_TABLE_HYB_OFF  ] = sizeof(double)*g_hyb_off_nye*g_hyb_off_nsumy*HYB_OFF_NVAR;
   EoS_TableSize[NUC_TABLE_HYB_TAB  ] = sizeof(real  )*g_hyb_tab_nrho*g_hyb_tab_ntemp*g_hyb_off_nye*g_hyb_off_nsumy*HYB_TAB_NVAR;
#  endif

   if ( MPI_Rank == 0 )
   {
      long TotalSize = 0;
      for (int t=0; t<NUC_TABLE_NPTR; t++)   TotalSize += EoS_TableSize[t];

      Aux_Message( stdout, "NOTE : total memory requirement in GPU nuclear EoS table = %ld MB\n", TotalSize/(1<<20) );
   }


// allocate GPU memory and transfer tables to GPU
// --> unlike other CPU-GPU data transfer in the code, here we do not allocate page-locked host memory (i.e., cudaHostAlloc())
//     since these tables will be transferred just once
   for (int t=0; t<NUC_TABLE_NPTR; t++)
   {
      CUDA_CHECK_ERROR(  cudaMalloc( (void**) &d_EoS_Table[t], EoS_TableSize[t] )  );
      CUDA_CHECK_ERROR(  cudaMemcpy( d_EoS_Table[t], h_EoS_Table[t], EoS_TableSize[t], cudaMemcpyHostToDevice )  );
   }

} // FUNCTION : CUAPI_PassNuclearEoSTable2GPU



#endif // #if ( defined GPU  &&  MODEL == HYDRO  &&  EOS == EOS_NUCLEAR )
