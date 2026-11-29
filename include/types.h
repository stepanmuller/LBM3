#pragma once

#include <iostream>
#include <sstream>
#include <cmath>
#include <fstream> 
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <climits>
#include <string>
#include <vector>
#include <algorithm>
#include <new>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <unistd.h>
#include <initializer_list>
#include <utility>

#include <TNL/Algorithms/parallelFor.h>
#include <TNL/Algorithms/AtomicOperations.h>
#include <TNL/Algorithms/reduce.h>
#include <TNL/Algorithms/scan.h>
#include <TNL/Algorithms/sort.h>
#include <TNL/Containers/Array.h>
#include <TNL/Containers/Vector.h>
#include <TNL/Containers/NDArray.h>
#include <TNL/Containers/StaticArray.h>
#include <TNL/Timer.h>
#include <TNL/Allocators/CudaManaged.h>

//------------------------------------------------------------------------------------
//--------------------------- ARRAYS, VECTORS  ---------------------------------------
//------------------------------------------------------------------------------------

using BoolArrayType = TNL::Containers::Vector< bool, TNL::Devices::Cuda, size_t >;
using BoolArrayTypeCPU = TNL::Containers::Vector< bool, TNL::Devices::Host, size_t >;

using BoolArray2DType = TNL::Containers::NDArray< bool, 
												TNL::Containers::SizesHolder< size_t, 0, 0 >,
												std::index_sequence< 0, 1 >,
												TNL::Devices::Cuda >;
												
using IntArrayType = TNL::Containers::Vector< int, TNL::Devices::Cuda, size_t >;
using IntConstViewType = IntArrayType::ConstViewType;
using IntArrayTypeCPU = TNL::Containers::Vector< int, TNL::Devices::Host, size_t >;

using IntArray2DType = TNL::Containers::NDArray< int, 
												TNL::Containers::SizesHolder< size_t, 0, 0 >,
												std::index_sequence< 0, 1 >,
												TNL::Devices::Cuda >;
using IntArray2DTypeCPU = TNL::Containers::NDArray< int, 
												TNL::Containers::SizesHolder< size_t, 0, 0 >,
												std::index_sequence< 0, 1 >,
												TNL::Devices::Host >;
												
using IntArray3DType = TNL::Containers::NDArray< int, 
												TNL::Containers::SizesHolder< size_t, 0, 0, 0 >,
												std::index_sequence< 0, 1, 2 >,
												TNL::Devices::Cuda >;
												

using IntArray2DType = TNL::Containers::NDArray< int, 
												TNL::Containers::SizesHolder< size_t, 0, 0 >,
												std::index_sequence< 0, 1 >,
												TNL::Devices::Cuda >;

using IntPairType = TNL::Containers::StaticArray< 2, int >;											
using IntTripleType = TNL::Containers::StaticArray< 3, int >;

using Uint8_tArrayType = TNL::Containers::Vector< uint8_t, TNL::Devices::Cuda, size_t >;

using Uint32_tArrayType = TNL::Containers::Vector< uint32_t, TNL::Devices::Cuda, size_t >;
using Uint32_tConstViewType = Uint32_tArrayType::ConstViewType;

using Uint32_tArray2DType = TNL::Containers::NDArray< uint32_t, 
												TNL::Containers::SizesHolder< size_t, 0, 0 >,
												std::index_sequence< 0, 1 >,
												TNL::Devices::Cuda >;
using Uint32_tConstView2DType = Uint32_tArray2DType::ConstViewType;

using Uint3ArrayType = TNL::Containers::Vector< uint3, TNL::Devices::Cuda, size_t >;

using FloatArrayType = TNL::Containers::Vector< float, TNL::Devices::Cuda, size_t >;
using FloatViewType = FloatArrayType::ViewType;
using FloatArrayTypeCPU = TNL::Containers::Vector< float, TNL::Devices::Host, size_t >;

using FloatArray2DType = TNL::Containers::NDArray< float, 
												TNL::Containers::SizesHolder< size_t, 0, 0 >,
												std::index_sequence< 0, 1 >,
												TNL::Devices::Cuda >;
using FloatConstView2DType = FloatArray2DType::ConstViewType;
using FloatArray2DTypeCPU = TNL::Containers::NDArray< float, 
												TNL::Containers::SizesHolder< size_t, 0, 0 >,
												std::index_sequence< 0, 1 >,
												TNL::Devices::Host >;
												
using FloatArray3DType = TNL::Containers::NDArray< float, 
												TNL::Containers::SizesHolder< size_t, 0, 0, 0 >,
												std::index_sequence< 0, 1, 2 >,
												TNL::Devices::Cuda >;
using FloatArray3DTypeCPU = TNL::Containers::NDArray< float, 
												TNL::Containers::SizesHolder< size_t, 0, 0, 0 >,
												std::index_sequence< 0, 1, 2 >,
												TNL::Devices::Host >;
												
using LongLongArrayType = TNL::Containers::Vector< long long, TNL::Devices::Cuda, size_t >;

using SixFloatArrayType = TNL::Containers::StaticArray<6, float>;

//------------------------------------------------------------------------------------
//--------------------------------- STRUCTS  -----------------------------------------
//------------------------------------------------------------------------------------

struct BoundsStruct { float xMin = 0.f; float yMin = 0.f; float zMin = 0.f; float xMax = 0.f; float yMax = 0.f; float zMax = 0.f; 
						float rxMax = 0.f; float ryMax = 0.f; float rzMax = 0.f; }; 

struct InfoStruct { float gridID = 0; unsigned long long gridMemoryBytes = 0LL; 
					int iterationsFinished = 0; int iterationsSinceTrackerReset = 0;
					float res = 1.f; float ox = 0.f; float oy = 0.f; float oz = 0.f; 
					BoundsStruct Bounds;
					float nu = 1.f; float dtPhys = 1.f; 
					int cellCountX = 0; int cellCountY = 0; int cellCountZ = 0; 
					int cellCount = 0; 
					bool esotwistFlipper = 0; 
					bool useRotors = true;
					float iRegulatorInlet = 0.f; float iRegulatorOutlet = 0.f; };
					
struct BCStruct { 	float dRho = 0.f; float ux = 0.f; float uy = 0.f; float uz = 0.f; 
					float gx = 0.f; float gy = 0.f; float gz = 0.f; 
					int wallID = -1; int openBCID = 0; bool useIBB = true;
					bool dirichletU = false; bool dirichletRho = false; bool periodic = false;
					bool nonReflective = true; float nonReflectiveBeta = 7.f; 
					float collisionLimiter = 0.05f; float nuMultiplier = 1.f; };
					
// MneqStruct holds non equillibrium corrections for more accurate MBBC. In case of an outlet they are extrapolated from interior.
// Only moments that are actually used at least once in the MBBC loop are included in this struct
struct MneqStruct {	float mneq200 = 0.f; float mneq020 = 0.f; float mneq002 = 0.f;
					float mneq011 = 0.f; float mneq101 = 0.f; float mneq110 = 0.f; 
					float mneq210 = 0.f; float mneq201 = 0.f; float mneq120 = 0.f;
					float mneq021 = 0.f; float mneq102 = 0.f; float mneq012 = 0.f;
					float mneq022 = 0.f; float mneq202 = 0.f; float mneq220 = 0.f; };
					
// IJK holds cell indexes on X, Y, Z axes within the Grid that owns it
struct IJKArrayStructCPU; // just declaring first
struct IJKArrayStruct { IntArrayType iArray; IntArrayType jArray; IntArrayType kArray; 
						IJKArrayStruct() = default;
						// Constructor copies data from IJKArrayStructCPU
						IJKArrayStruct( const IJKArrayStructCPU& IJKCPU );
					};

struct IJKArrayStructCPU { 	IntArrayTypeCPU iArray; IntArrayTypeCPU jArray; IntArrayTypeCPU kArray; 
							IJKArrayStructCPU() = default;
							// Constructor copies data from IJKArrayStruct (GPU)
							IJKArrayStructCPU( const IJKArrayStruct& IJK )
							{
								iArray = IJK.iArray; 
								jArray = IJK.jArray;
								kArray = IJK.kArray;
							}
						};
inline IJKArrayStruct::IJKArrayStruct(const IJKArrayStructCPU& IJKCPU) {
    iArray = IJKCPU.iArray;
    jArray = IJKCPU.jArray;
    kArray = IJKCPU.kArray;
}

struct CompressedIJKNBRStruct { IntArrayType shifterArray; 
								IntArrayType iArray; IntArrayType jArray; IntArrayType kArray; 
								IntArrayType jPlusArray; IntArrayType kPlusArray; IntArrayType jkPlusArray; };

struct RayMapStruct { int gridID = 0; long long totalHitCount = 0LL; IntArrayType rayMapArray; LongLongArrayType hitCounterScanArray; };

struct VoxelizerStruct { InfoStruct Info; std::vector<RayMapStruct> rayMaps; RayMapStruct rayMapTotal; };

// NBR holds:
// Connectivity for Esotwist: indexes of 2 neighbours in the positive direction jPlus, kPlus. 
// jkPlus is always reached as jPlus[kPlus]
// Thanks to cell sorting where X runs the fastest, the indexes for remaining 4 neighbours iPlus, ijPlus, ikPlus, ijkPlus are just +1 to self, jPlus, kPlus, jkPlus.
// Then it holds 2 more neighbour indexes in the main negative directions jMinus, kMinus (iMinus would be self-1)
// In addition to that it holds a bit packed array of uint8_t, whose bits are 1 if the respective neighbour is also truly geometric neighbour (there is no gap between)
// There 7 used bits are ordered as is iPlus, jPlus, ijPlus, kPlus, ikPlus, jkPlus, ijkPlus
struct NBRArrayStruct { IntArrayType jPlusArray; IntArrayType kPlusArray;
						IntArrayType jMinusArray; IntArrayType kMinusArray; 
						Uint8_tArrayType isGeometricBitPackedMarkerArray; }; 
										
struct NBRStruct { 	int self;
					int iPlus; int jPlus; int kPlus; int ijPlus; int ikPlus; int jkPlus; int ijkPlus; 
					int iMinus; int jMinus; int kMinus; }; 

struct SkeletonGridStruct { InfoStruct Info; BoolArrayType keepCellMarkerArray; };

struct GridBuilderStruct { 	InfoStruct Info; IJKArrayStruct IJK; NBRArrayStruct NBR; 
							FloatArray2DType fArray; 
							IntArrayType parentMapArray; IntArrayType wallIDArray; IntArrayType wallIDArrayFull; IntArrayType wallAdjacentCellList;
							BoolArray2DType linkExistenceMarkerArray; FloatArray2DType linkLengthArray; BoolArray2DType linkPiercesInterfaceMarkerArray;
							BoolArrayType keepCellMarkerArray; BoolArrayType wallMarkerArray; 
							BoolArrayType refinementMarkerArray; BoolArrayType deepRefinementMarkerArray;
							BoolArrayType fineToCoarseMarkerArray; BoolArrayType coarseToFineMarkerArray;
							BoolArrayType parentInterfaceMarkerArray; BoolArrayType interfaceOverlapMarkerArray;
							BoolArrayType parentFineToCoarseMarkerArray; BoolArrayType needValuesFromCoarseMarkerArray;
							SkeletonGridStruct SkeletonGrid; }; 

struct InterfaceStruct { 	int interfaceCount = 0; IntArrayType indexArray; IntArrayType childMapArray; 
							int leftoverCount = 0; IntArrayType leftoverIndexArray; IntArrayType leftoverParentMapArray;
							IntArrayType leftoverNbrIArray; IntArrayType leftoverNbrJArray; IntArrayType leftoverNbrKArray; };
	
struct WallStruct{ int wallAdjacentCount = 0; IntArrayType indexArray; IntArrayType wallMapArray; Uint32_tArrayType wallDataArray; Uint32_tArray2DType linkLengthArray;
					FloatArrayType gxArray; FloatArrayType gyArray; FloatArrayType gzArray; };
// wallMapArray contains: -3 = this cell itself is a wall, -2 = free fluid cell under a parent interface so dont track force, -1 = free fluid

struct RotorInfoStruct { 	float rotorID = 0; float radiansPerSecond = 0.f; double radiansElapsed = 0.f;
							BoundsStruct Bounds; float res = 1.f; int cellCountX = 0; int cellCountY = 0; int cellCountZ = 0; 
							// rotor will rotate along an axis which passes through ox, oy, oz
							// and is parallel to x, y or z
							float ox = 0.f; float oy = 0.f; float oz = 0.f; 
							bool rotateAlongX = false; bool rotateAlongY = false; bool rotateAlongZ = false; };

struct RotorStruct{ RotorInfoStruct Info;				
					IntArrayType indexArray; IntArrayType rotorMapArray; Uint32_tArrayType interpolationArray; 
					FloatArrayType gxArray; FloatArrayType gyArray; FloatArrayType gzArray; };
					
struct RotorViewStruct{ RotorInfoStruct Info; 
						IntConstViewType indexView; IntConstViewType rotorMapView; Uint32_tConstViewType interpolationView;
						FloatViewType gxView; FloatViewType gyView; FloatViewType gzView; };	
						
using RotorViewsType = std::vector<RotorViewStruct, TNL::Allocators::CudaManaged<RotorViewStruct>>;	

struct OpenBCArrayStruct{ int openBCID = 0; int openBCCount = 0; int trackFlowCount = 0; 
							IntArrayType indexArray; IntArrayType sourceArray;
							FloatArrayType dRhoRefArray; FloatArrayType uNormalRefArray; 
							FloatArrayType dRhoCumulativeArray; FloatArrayType uNormalCumulativeArray; };
							
struct PeriodicBCStruct{ int periodicBCCount = 0; IntArrayType indexArray; IntArrayType sourceArray; };
		
struct GridStruct { InfoStruct Info; 
					FloatArray2DType fArray; 
					CompressedIJKNBRStruct IJKNBR;
					WallStruct Wall;
					std::vector<RotorStruct> rotors; RotorViewsType rotorViews;
					InterfaceStruct CoarseToFineInterface; InterfaceStruct FineToCoarseInterface; 
					std::vector<OpenBCArrayStruct> openBCs; PeriodicBCStruct PeriodicBC; }; 	
					
struct STLStructCPU { 	int triangleCount = 0;
						FloatArrayTypeCPU axArray; FloatArrayTypeCPU ayArray; FloatArrayTypeCPU azArray; 
						FloatArrayTypeCPU bxArray; FloatArrayTypeCPU byArray; FloatArrayTypeCPU bzArray; 
						FloatArrayTypeCPU cxArray; FloatArrayTypeCPU cyArray; FloatArrayTypeCPU czArray; 
						BoundsStruct Bounds; }; 

struct STLStruct { 	static constexpr int threadsToTrianglesRatio = 4;
					int triangleCount = 0; float binSize = 0.f; static constexpr int avgTrianglesPerBin = 10;
					int binCountX = 0; int binCountY = 0; int binCountZ = 0; 
					float oxBin = 0.f; float oyBin = 0.f; float ozBin = 0.f;
					FloatArrayType axArray; FloatArrayType ayArray; FloatArrayType azArray; 
					FloatArrayType bxArray; FloatArrayType byArray; FloatArrayType bzArray; 
					FloatArrayType cxArray; FloatArrayType cyArray; FloatArrayType czArray; 
					BoundsStruct Bounds; 
					IntArrayType raysPerTriangleCounterArray;
					IntArrayType threadToTriangleMapArray;
					IntArrayType binArray; IntArrayType firstInBinArray;
					STLStruct() = default;
					// Constructor copies data from STLStructCPU
					STLStruct( const STLStructCPU& STLCPU )
					{
						triangleCount = STLCPU.triangleCount;
						axArray = STLCPU.axArray; ayArray = STLCPU.ayArray;	azArray = STLCPU.azArray; 
						bxArray = STLCPU.bxArray; byArray = STLCPU.byArray;	bzArray = STLCPU.bzArray; 
						cxArray = STLCPU.cxArray; cyArray = STLCPU.cyArray;	czArray = STLCPU.czArray; 
						Bounds = STLCPU.Bounds;	
					}
				};

struct SectionCutStruct { 	FloatArray2DType dRhoArray; FloatArray2DType uxArray; FloatArray2DType uyArray; FloatArray2DType uzArray; 
							FloatArray2DType markerArray; IntArray2DType gridIDArray; };
							
struct SectionCutStructCPU { 	FloatArray2DTypeCPU dRhoArray; FloatArray2DTypeCPU uxArray; FloatArray2DTypeCPU uyArray; FloatArray2DTypeCPU uzArray; 
								FloatArray2DTypeCPU markerArray; IntArray2DTypeCPU gridIDArray; };
								
struct TrackerStruct { 	int iterationsFinished = 0; int openBCCount = 0; int wallCount = 0; int rotorCount = 0; float averagePercent = 30.f;
						FloatArray2DTypeCPU normalVelocityArray; FloatArray2DTypeCPU massFlowArray; FloatArray2DTypeCPU momentumThrustArray; 
						FloatArray2DTypeCPU pressureArray; FloatArray2DTypeCPU pressurePowerArray; FloatArray2DTypeCPU normalKineticPowerArray; 
						FloatArray2DTypeCPU wallFxArray; FloatArray2DTypeCPU wallFyArray; FloatArray2DTypeCPU wallFzArray;
						FloatArray2DTypeCPU wallTxArray; FloatArray2DTypeCPU wallTyArray; FloatArray2DTypeCPU wallTzArray;
						FloatArray2DTypeCPU rotorFxArray; FloatArray2DTypeCPU rotorFyArray; FloatArray2DTypeCPU rotorFzArray;
						FloatArray2DTypeCPU rotorTxArray; FloatArray2DTypeCPU rotorTyArray; FloatArray2DTypeCPU rotorTzArray; 
						// custom variable array to hold any number of custom definitions
						bool TRACK_CUSTOM_VARIABLES = false; FloatArray2DTypeCPU customArray; std::vector<std::string> customNames; std::vector<std::string> customUnits;
						// now tiny arrays that only hold the value from the last iteration, 1D dimension openBCCount, wallCount, rotorCount
						FloatArrayTypeCPU normalVelocity; FloatArrayTypeCPU massFlow; FloatArrayTypeCPU momentumThrust; 
						FloatArrayTypeCPU pressure; FloatArrayTypeCPU pressurePower; FloatArrayTypeCPU normalKineticPower; 
						FloatArrayTypeCPU wallFx; FloatArrayTypeCPU wallFy; FloatArrayTypeCPU wallFz;
						FloatArrayTypeCPU wallTx; FloatArrayTypeCPU wallTy; FloatArrayTypeCPU wallTz;
						FloatArrayTypeCPU rotorFx; FloatArrayTypeCPU rotorFy; FloatArrayTypeCPU rotorFz;
						FloatArrayTypeCPU rotorTx; FloatArrayTypeCPU rotorTy; FloatArrayTypeCPU rotorTz; };	
						
struct FlowReportStruct { 	float normalVelocity = 0.f; float massFlow = 0.f; float momentumThrust = 0.f;
							float pressure = 0.f; float pressurePower = 0.f; float normalKineticPower = 0.f; 
							float areamm2 = 0.f; };	
							
struct FlowReductionResult { 	float velocity = 0.f; float densityVelocity = 0.f;	float momentum = 0.f;
								float dRho = 0.f; float kinetic = 0.f; int cellCount = 0; };	
								
enum PlaneEnum { XY, ZY, ZX };			
