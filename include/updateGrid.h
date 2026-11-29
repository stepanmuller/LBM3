#pragma once

#include "./updateInterface.h"

#include "./applyCollision.h"
#include "./esotwistStreamingFunctions.h"
#include "./cellFunctions.h"
#include "./NBRFunctions.h"
#include "./rotorFunctions.h"

#include "./boundaryConditions/interpolatedBouncebackFunctions.h"
#include "./boundaryConditions/restoreRho.h"
#include "./boundaryConditions/restoreUxUyUz.h"
#include "./boundaryConditions/applyMBBC.h"

void updateSingleGrid( GridStruct &Grid )
{	
	InfoStruct &Info = Grid.Info;
	
	auto fView  = Grid.fArray.getView();
	const bool &esotwistFlipper = Grid.Info.esotwistFlipper;
	auto shifterView = Grid.IJKNBR.shifterArray.getConstView();	
	auto iView = Grid.IJKNBR.iArray.getConstView();
	auto jView = Grid.IJKNBR.jArray.getConstView();
	auto kView = Grid.IJKNBR.kArray.getConstView();
	auto jPlusView = Grid.IJKNBR.jPlusArray.getConstView();
	auto kPlusView = Grid.IJKNBR.kPlusArray.getConstView();
	auto jkPlusView = Grid.IJKNBR.jkPlusArray.getConstView();
	auto wallMapView = Grid.Wall.wallMapArray.getConstView();
	auto wallDataView = Grid.Wall.wallDataArray.getConstView();
	auto linkLengthView = Grid.Wall.linkLengthArray.getConstView();
	auto gxWallView = Grid.Wall.gxArray.getView();
	auto gyWallView = Grid.Wall.gyArray.getView();
	auto gzWallView = Grid.Wall.gzArray.getView();
	
	const int rotorCount = Grid.rotorViews.size();
	auto* rotorViews = Grid.rotorViews.data();
	// Advance rotors and synchronize rotor Info
	constexpr double twoPi = 6.283185307179586476925286766559;
	for (int rotorID = 0; rotorID < rotorCount; rotorID++)
	{
		auto& RotorInfo = Grid.rotors[rotorID].Info;
		RotorInfo.radiansElapsed = std::fmod(	RotorInfo.radiansElapsed + static_cast<double>(Info.dtPhys) * RotorInfo.radiansPerSecond,	twoPi);
		// fmod can return a negative remainder.
		if (RotorInfo.radiansElapsed < 0.0) RotorInfo.radiansElapsed += twoPi;
		// Adding twoPi to a tiny negative remainder can round to twoPi.
		if (RotorInfo.radiansElapsed >= twoPi) RotorInfo.radiansElapsed = 0.0;
		Grid.rotorViews[rotorID].Info = RotorInfo;
	}
	
	auto cellLambda = [=] __cuda_callable__ ( const int cell ) mutable
	{
		// read wallMap, early return if the cell itself is a wall
		const int wallMap = wallMapView( cell );
		if ( wallMap == -3 ) return; // this cell itself is a wall
		
		// decide if we track force for this cell. We dont track force if the cell is under a an interface overlap
		bool trackForce = true;
		if ( wallMap == -2 ) trackForce = false; // fluid cell under an interface overlap -> dont track force
		
		// read wallData if this is a wall adjacent cell. So far only unpack wallID and interfaceOverlapMarker
		uint32_t wallData = 0u;
		int wallID = -1; 
		if ( wallMap >= 0 )
		{
			wallData = wallDataView( wallMap );
			bool interfaceOverlapMarker;
			unpackWallID( wallData, wallID, interfaceOverlapMarker );
			if ( interfaceOverlapMarker ) trackForce = false;
		}
		
		// fill iCell, jCell, kCell and NBR
		int iCell, jCell, kCell;
		NBRStruct NBR;
		getCompressedIJKNBR( cell, iCell, jCell, kCell, NBR, 
							shifterView, iView, jView, kView, jPlusView, kPlusView, jkPlusView,
							Info );
							
		// read pre collision f
		float f[27];
		int cellReadIndex[27];
		int fReadIndex[27];
		getPreCollisionIndex( cellReadIndex, fReadIndex, NBR, esotwistFlipper );
		for ( int direction = 0; direction < 27; direction++ )	f[direction] = fView(fReadIndex[direction], cellReadIndex[direction]);
		
		// calculate current state
		float dRho, ux, uy, uz;
		getDRhoUxUyUz( dRho, ux, uy, uz, f );
		// setup BC struct and load the current state into it
		// we will then pass the current state into the getLocalBC function so that BC can also be a function of the current state 
		// example: get forcing for rotating domain as a function of rho, ux, uy, uz
		BCStruct BC;
		BC.wallID = wallID;
		BC.dRho = dRho; BC.ux = ux; BC.uy = uy; BC.uz = uz;
		getLocalBC( BC, iCell, jCell, kCell, Info );
		
		// process the rotors
		if ( rotorCount > 0 )
		{
			// the rotor needs x, y, z, Info as input, we have that
			float x, y, z;
			getXYZFromIJKCellIndex( iCell, jCell, kCell, x, y, z, Info );
			// In case that gx, gy, gz is already non zero, for the rotor pretend that this forcing is already applied and results in shifted velocity
			// This is because we want to ensure that after forcing, the target velocity is achieved, so the rotor must only supply
			// the part of the force that is missing
			const float rho = dRho + 1.f;
			const float rhoInv = 1.f / rho;
			const float uxPreRotor = ( ux * rho + BC.gx) * rhoInv;
			const float uyPreRotor = ( uy * rho + BC.gy) * rhoInv;
			const float uzPreRotor = ( uz * rho + BC.gz) * rhoInv;
			// it can also happen that there are more slightly overlapping rotors ( gear pump! )
			// because of this, we will be tracking the cumulative rotor forcing fraction
			float forcingFractionCumulative = 0.f;
			// when browsing a rotor:
			// 1) find its fraction
			// 2) if rotorFractionCumulative + fraction > 1, 
			//			fraction = 1 - rotorFractionCumulative 
			//			set rotorFractionCumulative to 1
			// 	  else, rotorFractionCumulative += fraction
			// 3) proceed by doing BC.gx += gxRotor * fraction, etc -> this eventually results in BC having the complete forcing
			// 4) after the rotor processing, check if rotorFractionCumulative >= 1, break if so
			for (int rotorID = 0; rotorID < rotorCount; rotorID++)
			{
				processRotor( BC, rho, uxPreRotor, uyPreRotor, uzPreRotor, x, y, z, forcingFractionCumulative, trackForce, Info, rotorViews[rotorID] );
				// this adds rotor forcing to the BC forcing
				if ( forcingFractionCumulative >= 1.f ) break;
			}
			if ( forcingFractionCumulative > 0.f ) BC.collisionLimiter *= 1.f - std::clamp(forcingFractionCumulative, 0.f, 1.f);
		}
		
		applyCollision( f, BC, Info.nu );
		
		// do writes for the fluid branch and exit
		if ( wallMap < 0 )
		{
			int cellWriteIndex[27]; 
			int fWriteIndex[27];
			getPostCollisionIndex( cellWriteIndex, fWriteIndex, NBR, esotwistFlipper );
			for ( int direction = 0; direction < 27; direction++ ) fView( fWriteIndex[direction], cellWriteIndex[direction] ) = f[direction]; 
			return;
		}
		
		// if we got here, we are dealing with a wall adjacent fluid cell
		// apply IBB. f[direction] which would get streamed into a wall get overwritten.
		// In their place, we will find f[inverseDirection] that we need to receive from the wall next round.
		// use bit packed wallLinkMarker to remember which directions the walls are, also track the forces
		float gxWall = 0.f; float gyWall = 0.f; float gzWall = 0.f;
		applyIBB( fView, NBR, esotwistFlipper, f, BC, Info.nu, gxWall, gyWall, gzWall, wallData, wallMap, linkLengthView );
		
		// write all directions. If there is a wall, switch the writing index to next pre-collision and inverse direction
		int cellWriteIndex = 0; 
		int fWriteIndex = 0;
		for ( int direction = 0; direction < 27; direction++ )
		{
			const bool linkExists = direction != 0 && (wallData & (1u << direction)) != 0u;
			if ( linkExists ) 
			{
				// f[direction] would point into a wall, so instead we write the incoming distribution from the wall
				const int inverseDirection = INVERSE_DIRECTIONS[ direction ];
				getNextPreCollisionIndexSingle( cellWriteIndex, fWriteIndex, NBR, esotwistFlipper, inverseDirection );
				fView( fWriteIndex, cellWriteIndex ) = f[direction]; 
			}
			else
			{
				// regular post collision write of f[direction]
				getPostCollisionIndexSingle( cellWriteIndex, fWriteIndex, NBR, esotwistFlipper, direction );
				fView( fWriteIndex, cellWriteIndex ) = f[direction]; 
			}
		}
	
		// last step: write force
		if constexpr (!TRACK_WALL_FORCE) return;
		if ( !trackForce ) return;
		gxWallView( wallMap ) += gxWall;
		gyWallView( wallMap ) += gyWall;
		gzWallView( wallMap ) += gzWall;
	};
	TNL::Algorithms::parallelFor<TNL::Devices::Cuda>(0, Info.cellCount, cellLambda );
	
	applyStreaming( Grid );
	
	// Now apply open boundary conditions
	for ( int openBCID = 0; openBCID < (int)Grid.openBCs.size(); openBCID++ )
	{
		OpenBCArrayStruct &OpenBC = Grid.openBCs[ openBCID ];
		auto indexView = OpenBC.indexArray.getConstView();
		auto sourceView = OpenBC.sourceArray.getConstView();
		auto dRhoRefView = OpenBC.dRhoRefArray.getView();
		auto uNormalRefView = OpenBC.uNormalRefArray.getView();
		auto dRhoCumulativeView = OpenBC.dRhoCumulativeArray.getView();
		auto uNormalCumulativeView = OpenBC.uNormalCumulativeArray.getView();
		// loop over open boundary cells
		auto cellLambda = [=] __cuda_callable__ ( const int index ) mutable
		{
			const int cell = indexView( index );
			
			// read wallMap, this is to find if we should track flow through this cell
			// we dont track flow if the cell is under an interface overlap
			const int wallMap = wallMapView( cell );
			bool trackFlow = true;
			if ( wallMap == -2 ) trackFlow = false; // fluid cell under an interface overlap -> dont track flow
			
			// read wallData if this is a wall adjacent cell. So far only unpack wallID and interfaceOverlapMarker
			uint32_t wallData = 0u;
			int wallID = -1; 
			if ( wallMap >= 0 )
			{
				wallData = wallDataView( wallMap );
				bool interfaceOverlapMarker;
				unpackWallID( wallData, wallID, interfaceOverlapMarker );
				if ( interfaceOverlapMarker ) trackFlow = false;
			}
			
			// fill iCell, jCell, kCell and NBR
			int iCell, jCell, kCell;
			NBRStruct NBR;
			getCompressedIJKNBR( cell, iCell, jCell, kCell, NBR, 
								shifterView, iView, jView, kView, jPlusView, kPlusView, jkPlusView,
								Info );
			
			// identify outer normal
			int outerNormalX, outerNormalY, outerNormalZ;
			getOuterNormal( iCell, jCell, kCell, outerNormalX, outerNormalY, outerNormalZ, Info ); 
			
			// count adjacent faces -> this informs about cell type, 1=face cell, 2=edge cell, 3=corner cell
			const int adjacentFaceCount = ( outerNormalX != 0 ) + ( outerNormalY != 0 ) + ( outerNormalZ != 0 );
			
			// get BC
			BCStruct BC;
			getOpenBC( BC, iCell, jCell, kCell, Info );
			
			// allocate f, index arrays and macroscopic variables of an interior source cell
			float f[27];
			int cellIndex[27];
			int fIndex[27];
			int cellSource;
			float dRhoSource, uxSource, uySource, uzSource;
			MneqStruct mneq;
			bool extrapolateMoments = false;
			
			// the source is always loaded unless this is a face cell with dirichletU
			// write dRhoSource, uxSource, uySource, uzSource. Distributions of the source are not used afterwards.
			if ( !( adjacentFaceCount==1 && BC.dirichletU ) )
			{
				cellSource = sourceView( index );
				int iSource, jSource, kSource;
				NBRStruct NBRSource;
				getCompressedIJKNBR( cellSource, iSource, jSource, kSource, NBRSource,
									shifterView, iView, jView, kView,
									jPlusView, kPlusView, jkPlusView, Info );

				if ( wallMapView( cellSource ) == -3 ) // if source is a wall, save the prescribed wall velocity
				{
					BCStruct WallBC;
					WallBC.wallID = wallID;
					getLocalBC( WallBC, iSource, jSource, kSource, Info );
					uxSource = WallBC.ux;
					uySource = WallBC.uy;
					uzSource = WallBC.uz;
					dRhoSource = 0.f; // Unused for solid sources.
				}
				else // source is fluid
				{
					getPreCollisionIndex( cellIndex, fIndex, NBRSource, esotwistFlipper );
					for ( int direction = 0; direction < 27; direction++ )
						f[direction] = fView( fIndex[direction], cellIndex[direction] );
					getDRhoUxUyUz( dRhoSource, uxSource, uySource, uzSource, f );
					
					if ( BC.dirichletRho ) // pressure outlet -> extrapolate moments
					{
						extrapolateMoments = true;
						// Temporarily store full raw source moments, not just the neq part.
						// Open boundary conditions are not well conditioned -> compensate.
						for ( int direction = 0; direction < 27; direction++ )
							f[direction] += DIRECTION_WEIGHTS[direction];

						mneq.mneq200 = f[POO] + f[MOO]
									 + f[PPO] + f[PMO] + f[MPO] + f[MMO] + f[POP] + f[POM] + f[MOP] + f[MOM]
									 + f[PPP] + f[PPM] + f[PMP] + f[PMM] + f[MPP] + f[MPM] + f[MMP] + f[MMM];

						mneq.mneq020 = f[OPO] + f[OMO]
									 + f[PPO] + f[PMO] + f[MPO] + f[MMO] + f[OPP] + f[OPM] + f[OMP] + f[OMM]
									 + f[PPP] + f[PPM] + f[PMP] + f[PMM] + f[MPP] + f[MPM] + f[MMP] + f[MMM];

						mneq.mneq002 = f[OOP] + f[OOM]
									 + f[POP] + f[POM] + f[MOP] + f[MOM] + f[OPP] + f[OPM] + f[OMP] + f[OMM]
									 + f[PPP] + f[PPM] + f[PMP] + f[PMM] + f[MPP] + f[MPM] + f[MMP] + f[MMM];

						mneq.mneq011 = f[OPP] - f[OPM] - f[OMP] + f[OMM]
									 + f[PPP] - f[PPM] - f[PMP] + f[PMM] + f[MPP] - f[MPM] - f[MMP] + f[MMM];

						mneq.mneq101 = f[POP] - f[POM] - f[MOP] + f[MOM]
									 + f[PPP] - f[PPM] + f[PMP] - f[PMM] - f[MPP] + f[MPM] - f[MMP] + f[MMM];

						mneq.mneq110 = f[PPO] - f[PMO] - f[MPO] + f[MMO]
									 + f[PPP] + f[PPM] - f[PMP] - f[PMM] - f[MPP] - f[MPM] + f[MMP] + f[MMM];

						mneq.mneq210 = f[PPO] - f[PMO] + f[MPO] - f[MMO]
									 + f[PPP] + f[PPM] - f[PMP] - f[PMM] + f[MPP] + f[MPM] - f[MMP] - f[MMM];

						mneq.mneq201 = f[POP] - f[POM] + f[MOP] - f[MOM]
									 + f[PPP] - f[PPM] + f[PMP] - f[PMM] + f[MPP] - f[MPM] + f[MMP] - f[MMM];

						mneq.mneq120 = f[PPO] + f[PMO] - f[MPO] - f[MMO]
									 + f[PPP] + f[PPM] + f[PMP] + f[PMM] - f[MPP] - f[MPM] - f[MMP] - f[MMM];

						mneq.mneq021 = f[OPP] - f[OPM] + f[OMP] - f[OMM]
									 + f[PPP] - f[PPM] + f[PMP] - f[PMM] + f[MPP] - f[MPM] + f[MMP] - f[MMM];

						mneq.mneq102 = f[POP] + f[POM] - f[MOP] - f[MOM]
									 + f[PPP] + f[PPM] + f[PMP] + f[PMM] - f[MPP] - f[MPM] - f[MMP] - f[MMM];

						mneq.mneq012 = f[OPP] + f[OPM] - f[OMP] - f[OMM]
									 + f[PPP] + f[PPM] - f[PMP] - f[PMM] + f[MPP] + f[MPM] - f[MMP] - f[MMM];

						mneq.mneq022 = f[OPP] + f[OPM] + f[OMP] + f[OMM]
									 + f[PPP] + f[PPM] + f[PMP] + f[PMM] + f[MPP] + f[MPM] + f[MMP] + f[MMM];

						mneq.mneq202 = f[POP] + f[POM] + f[MOP] + f[MOM]
									 + f[PPP] + f[PPM] + f[PMP] + f[PMM] + f[MPP] + f[MPM] + f[MMP] + f[MMM];

						mneq.mneq220 = f[PPO] + f[PMO] + f[MPO] + f[MMO]
									 + f[PPP] + f[PPM] + f[PMP] + f[PMM] + f[MPP] + f[MPM] + f[MMP] + f[MMM];
					}
				}
			}

			// read known f only, calculate dRhoZ along the way
			getPreCollisionIndex( cellIndex, fIndex, NBR, esotwistFlipper );
			float dRhoZ = 0.f;
			for ( int direction = 0; direction < 27; direction++ )
			{
				const bool unknown = (	outerNormalX * CX_DIRECTIONS[direction] < 0 ||
									 	outerNormalY * CY_DIRECTIONS[direction] < 0 ||
										outerNormalZ * CZ_DIRECTIONS[direction] < 0 );
				if ( unknown ) continue;
				
				f[direction] = fView(fIndex[direction], cellIndex[direction]);
				
				const int product =   outerNormalX * CX_DIRECTIONS[ direction ]
									+ outerNormalY * CY_DIRECTIONS[ direction ]
									+ outerNormalZ * CZ_DIRECTIONS[ direction ];
				if ( product == 0 )	dRhoZ += f[direction];
				else dRhoZ += 2.f * f[direction];
				
				// open boundary conditions are not well conditioned -> compensate
				f[direction] += DIRECTION_WEIGHTS[direction];
			}
			
			// read rhoRef, uNormalRef
			const float dRhoRef = dRhoRefView( index );
			const float uNormalRef = uNormalRefView( index );
			
			// if it is an edge or corner cell, disable non reflectivity and switch to strict dirichlet,
			// because non reflectivity is only defined for face cells
			if ( TNL::abs( outerNormalX ) + TNL::abs( outerNormalY ) + TNL::abs( outerNormalZ ) != 1 )
			{
				BC.nonReflective = false;
			}
			
			// adjust rho, ux, uy, uz to avoid reflection if nonReflective is enabled
			// either way, also find the missing quantities
			if ( BC.dirichletRho )
			{
				if ( BC.nonReflective )
				{
					const float dRhoTarget = BC.dRho;
					const float cs = INVSQRT3;
					const float rhoTarget = dRhoTarget + 1.f;
					const float rhoTerm = ( ( dRhoZ - dRhoTarget ) / rhoTarget);
					const float numerator = 2.f * ( uNormalRef + cs * rhoTerm );
					const float rootContent = ( 1.f + cs - uNormalRef ) * ( 1.f + cs - uNormalRef ) + 4.f * ( uNormalRef + cs * rhoTerm );
					const float denominator = 1.f + cs - uNormalRef + std::sqrt( rootContent );
					const float uNormal = numerator / denominator;
					BC.dRho = ( dRhoZ - uNormal ) / ( 1.f + uNormal );
				}
				// this is a pressure outlet -> we need to find ux, uy, uz
				// if this is not a face cell, use all three velocities from the source
				if ( adjacentFaceCount > 1 ) { BC.ux = uxSource; BC.uy = uySource; BC.uz = uzSource; }
				else
				{
					// this is a pressure outlet face cell 
					// restore normal velocity from consistency condition
					// copy tangential velocities from the interior source = homogenous Neumann
					const float uNormal = ( dRhoZ - BC.dRho ) / ( BC.dRho + 1.f );
					if ( outerNormalX != 0 ) // x is normal
					{
						if ( outerNormalX > 0 ) BC.ux = uNormal;
						else BC.ux = - uNormal;
						BC.uy = uySource;
						BC.uz = uzSource;
					}
					else if ( outerNormalY != 0 ) // y is normal
					{
						if ( outerNormalY > 0 ) BC.uy = uNormal;
						else BC.uy = - uNormal;
						BC.ux = uxSource;
						BC.uz = uzSource;
					}
					else // z is normal
					{
						if ( outerNormalZ > 0 ) BC.uz = uNormal;
						else BC.uz = - uNormal;
						BC.ux = uxSource;
						BC.uy = uySource;
					}
				}
			}
			else if ( BC.dirichletU )
			{
				if ( BC.nonReflective )
				{
					float uNormalTarget = 0.f;
					if ( outerNormalX > 0 ) uNormalTarget =   BC.ux;
					if ( outerNormalX < 0 ) uNormalTarget = - BC.ux;
					if ( outerNormalY > 0 ) uNormalTarget =   BC.uy;
					if ( outerNormalY < 0 ) uNormalTarget = - BC.uy;
					if ( outerNormalZ > 0 ) uNormalTarget =   BC.uz;
					if ( outerNormalZ < 0 ) uNormalTarget = - BC.uz;
					const float cs = INVSQRT3;
					const float rhoRef = dRhoRef + 1.f;
					const float rhoTerm = ( ( dRhoZ - dRhoRef ) / rhoRef);
					const float numerator = 2.f * ( uNormalTarget + cs * rhoTerm );
					const float rootContent = ( 1.f + cs - uNormalTarget ) * ( 1.f + cs - uNormalTarget ) + 4.f * ( uNormalTarget + cs * rhoTerm );
					const float denominator = 1.f + cs - uNormalTarget + std::sqrt( rootContent );
					const float uNormal = numerator / denominator;
					if 		( outerNormalX > 0 ) BC.ux =   uNormal;
					else if ( outerNormalX < 0 ) BC.ux = - uNormal;
					else if ( outerNormalY > 0 ) BC.uy =   uNormal;
					else if ( outerNormalY < 0 ) BC.uy = - uNormal;
					else if ( outerNormalZ > 0 ) BC.uz =   uNormal;
					else if ( outerNormalZ < 0 ) BC.uz = - uNormal;
				}
				// this is a velocity inlet -> we need to find rho
				// if this is not a face cell, use rho from the source
				if ( adjacentFaceCount > 1 ) { BC.dRho = dRhoSource; }
				else
				{
					// this is a velocity inlet face cell 
					// find rho from consistency condition
					float uNormal;
					if 		( outerNormalX > 0 ) uNormal =   BC.ux;
					else if ( outerNormalX < 0 ) uNormal = - BC.ux;
					else if ( outerNormalY > 0 ) uNormal =   BC.uy;
					else if ( outerNormalY < 0 ) uNormal = - BC.uy;
					else if ( outerNormalZ > 0 ) uNormal =   BC.uz;
					else 						 uNormal = - BC.uz; 
					BC.dRho = ( dRhoZ - uNormal ) / ( 1.f + uNormal );
				}
			}
			
			// Rescale the extrapolated moments and subtract the equilibrium part
			if ( extrapolateMoments )
			{
				const float BCrho = BC.dRho + 1.f;
				const float densityScale = BCrho / ( dRhoSource + 1.f );
				mneq.mneq200 = densityScale * mneq.mneq200 - ( (1.f/3.f) * BCrho + BCrho * BC.ux * BC.ux );
				mneq.mneq020 = densityScale * mneq.mneq020 - ( (1.f/3.f) * BCrho + BCrho * BC.uy * BC.uy );
				mneq.mneq002 = densityScale * mneq.mneq002 - ( (1.f/3.f) * BCrho + BCrho * BC.uz * BC.uz );
				mneq.mneq011 = densityScale * mneq.mneq011 - BCrho * BC.uy * BC.uz;
				mneq.mneq101 = densityScale * mneq.mneq101 - BCrho * BC.ux * BC.uz;
				mneq.mneq110 = densityScale * mneq.mneq110 - BCrho * BC.ux * BC.uy;
				mneq.mneq210 = densityScale * mneq.mneq210 - ( (1.f/3.f) * BCrho * BC.uy + BCrho * BC.ux * BC.ux * BC.uy );
				mneq.mneq201 = densityScale * mneq.mneq201 - ( (1.f/3.f) * BCrho * BC.uz + BCrho * BC.ux * BC.ux * BC.uz );
				mneq.mneq120 = densityScale * mneq.mneq120 - ( (1.f/3.f) * BCrho * BC.ux + BCrho * BC.ux * BC.uy * BC.uy );
				mneq.mneq021 = densityScale * mneq.mneq021 - ( (1.f/3.f) * BCrho * BC.uz + BCrho * BC.uy * BC.uy * BC.uz );
				mneq.mneq102 = densityScale * mneq.mneq102 - ( (1.f/3.f) * BCrho * BC.ux + BCrho * BC.ux * BC.uz * BC.uz );
				mneq.mneq012 = densityScale * mneq.mneq012 - ( (1.f/3.f) * BCrho * BC.uy + BCrho * BC.uy * BC.uz * BC.uz );
				mneq.mneq022 = densityScale * mneq.mneq022 
					- ( (1.f/9.f) * BCrho + (1.f/3.f) * BCrho * BC.uy * BC.uy + (1.f/3.f) * BCrho * BC.uz * BC.uz + BCrho * BC.uy * BC.uy * BC.uz * BC.uz );
				mneq.mneq202 = densityScale * mneq.mneq202 
					- ( (1.f/9.f) * BCrho + (1.f/3.f) * BCrho * BC.ux * BC.ux + (1.f/3.f) * BCrho * BC.uz * BC.uz + BCrho * BC.ux * BC.ux * BC.uz * BC.uz );
				mneq.mneq220 = densityScale * mneq.mneq220
					- ( (1.f/9.f) * BCrho + (1.f/3.f) * BCrho * BC.ux * BC.ux + (1.f/3.f) * BCrho * BC.uy * BC.uy + BCrho * BC.ux * BC.ux * BC.uy * BC.uy );
			}
			// now rho, ux, uy, uz is set as needed so go on calculate unknown f by using MBBC
			applyMBBC( outerNormalX, outerNormalY, outerNormalZ, BC, mneq, f );
						
			// write unknown f only
			for ( int direction = 0; direction < 27; direction++ )
			{
				const bool unknown = (	outerNormalX * CX_DIRECTIONS[direction] < 0 ||
									 	outerNormalY * CY_DIRECTIONS[direction] < 0 ||
										outerNormalZ * CZ_DIRECTIONS[direction] < 0 );
				if ( unknown ) 
				{
					// open boundary conditions are not well conditioned -> compensate
					f[direction] -= DIRECTION_WEIGHTS[direction];
					fView(fIndex[direction], cellIndex[direction]) = f[direction];
				}
			}
			
			// track reference values
			const float uNormal = (float)outerNormalX * BC.ux + (float)outerNormalY * BC.uy + (float)outerNormalZ * BC.uz;
			const float beta = BC.nonReflectiveBeta; // the larger beta is, the lower influence early iterations have on current reference values
			float alpha = beta / ( Info.iterationsFinished + beta + 10.f ); // using 10 just to avoid strong oscilation if iterationsFinished is < 10
			// if alpha gets very close to float precision, it could happen that the reference is effectively not updated at all
			// so then we boost alpha and only update the reference every 3^k iterations (choosing 3 to avoid aliasing with interface updates)
			int updateEvery = 1;
			while (alpha < 1.e-5f)
			{
				alpha *= 3.f;
				updateEvery *= 3; // 1, 3, 9, 27, ...
			}

			const bool updateReferenceThisTime =
				(Info.iterationsFinished % updateEvery == 0);
			
			if (updateReferenceThisTime)
			{
				dRhoRefView(index) = fmaf(alpha, BC.dRho - dRhoRef, dRhoRef);
				uNormalRefView(index) = fmaf(alpha, uNormal - uNormalRef, uNormalRef);
			}
			// track cumulative values
			if constexpr (!TRACK_OPEN_BOUNDARIES) return;
			if (!trackFlow) return;
			dRhoCumulativeView( index ) += BC.dRho;
			uNormalCumulativeView( index ) += uNormal;
		};
		TNL::Algorithms::parallelFor<TNL::Devices::Cuda>(0, OpenBC.openBCCount, cellLambda );
	}
	
	// Now apply periodic boundary conditions
	auto indexView = Grid.PeriodicBC.indexArray.getConstView();
	auto sourceView = Grid.PeriodicBC.sourceArray.getConstView();
	// loop over periodic BC cells
	auto periodicLambda = [=] __cuda_callable__ ( const int index ) mutable
	{
		const int cell = indexView( index );
		const int source = sourceView( index );
		float f[27];
		
		// read all f from source
		NBRStruct NBR;
		getCompressedNBR( source, NBR, shifterView, jPlusView, kPlusView, jkPlusView, Info );
		int cellReadIndex[27];
		int fReadIndex[27];
		getPreCollisionIndex( cellReadIndex, fReadIndex, NBR, esotwistFlipper );
		for ( int direction = 0; direction < 27; direction++ )  f[direction] = fView(fReadIndex[direction], cellReadIndex[direction]);
		
		// write all f to cell
		getCompressedNBR( cell, NBR, shifterView, jPlusView, kPlusView, jkPlusView, Info );
		int cellWriteIndex[27];
		int fWriteIndex[27];
		getPreCollisionIndex( cellWriteIndex, fWriteIndex, NBR, esotwistFlipper );
		for ( int direction = 0; direction < 27; direction++ )  fView(fWriteIndex[direction], cellWriteIndex[direction]) = f[direction];
	};
	TNL::Algorithms::parallelFor<TNL::Devices::Cuda>(0, Grid.PeriodicBC.periodicBCCount, periodicLambda );

	Info.iterationsSinceTrackerReset++; 
	Info.iterationsFinished++;
}

void updateAllGrids( std::vector<GridStruct>& grids, int level ) 
{
    updateSingleGrid( grids[ level ] );
    if (level < GRID_LEVEL_COUNT - 1 ) 
    {
        for ( int i = 0; i < 2; i++ ) updateAllGrids( grids, level + 1 );
        updateInterface( grids[level], grids[level + 1] );
    }
}
