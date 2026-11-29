import numpy as np
import copy
import sympy as sp
import os
import re

from getLatex import *

f    =  [ f"f_{{{i}}}" for i in range(27) ]
cx   =  [ 0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1,-1, 1, 0, 0,-1, 1, 0, 0,-1, 1,-1, 1, 1,-1,-1, 1 ]
cy   =  [ 0, 0, 0, 0, 0,-1, 1, 0, 0, 0, 0,-1, 1, 1,-1, 1,-1, 1,-1, 1,-1,-1, 1,-1, 1,-1, 1 ]
cz   =  [ 0, 0, 0,-1, 1, 0, 0,-1, 1, 1,-1, 0, 0,-1, 1, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1,-1, 1 ]

w    =  [ "8/27", 
		  "2/27", "2/27", "2/27 ", "2/27", "2/27", "2/27", 
		  "1/54", "1/54", "1/54", "1/54", "1/54", "1/54", "1/54", "1/54", "1/54", "1/54", "1/54", "1/54", 
		  "1/216", "1/216", "1/216", "1/216", "1/216", "1/216", "1/216", "1/216" ]

abcs =	[ "000", 
		  "100", "010", "001", 
		  "200", "020", "002", "011", "101", "110", 
		  "111", "210", "201", "120", "021", "102", "012", 
		  "022", "202", "220", "211", "121", "112" ]

meq = [ "rho",
		"rho * ux",
		"rho * uy",
		"rho * uz",
		"(1.f/3.f) * rho + rho * ux * ux",
		"(1.f/3.f) * rho + rho * uy * uy",
		"(1.f/3.f) * rho + rho * uz * uz",
		"rho * uy * uz",
		"rho * ux * uz",
		"rho * ux * uy",
		"rho * ux * uy * uz",
		"(1.f/3.f) * rho * uy + rho * ux * ux * uy",
		"(1.f/3.f) * rho * uz + rho * ux * ux * uz",
		"(1.f/3.f) * rho * ux + rho * ux * uy * uy",
		"(1.f/3.f) * rho * uz + rho * uy * uy * uz",
		"(1.f/3.f) * rho * ux + rho * ux * uz * uz",
		"(1.f/3.f) * rho * uy + rho * uy * uz * uz",
		"(1.f/9.f) * rho + (1.f/3.f) * rho * uy * uy + (1.f/3.f) * rho * uz * uz + rho * uy * uy * uz * uz",
		"(1.f/9.f) * rho + (1.f/3.f) * rho * ux * ux + (1.f/3.f) * rho * uz * uz + rho * ux * ux * uz * uz",
		"(1.f/9.f) * rho + (1.f/3.f) * rho * ux * ux + (1.f/3.f) * rho * uy * uy + rho * ux * ux * uy * uy",
		"(1.f/3.f) * rho * uy * uz + rho * ux * ux * uy * uz",
		"(1.f/3.f) * rho * ux * uz + rho * ux * uy * uy * uz",
		"(1.f/3.f) * rho * ux * uy + rho * ux * uy * uz * uz"
		]
		
mneq = ["0.f",
		"0.f",
		"0.f",
		"0.f",
		"mneq.mneq200",
		"mneq.mneq020",
		"mneq.mneq002",
		"mneq.mneq011",
		"mneq.mneq101",
		"mneq.mneq110",
		"mneq.mneq111",
		"mneq.mneq210",
		"mneq.mneq201",
		"mneq.mneq120",
		"mneq.mneq021",
		"mneq.mneq102",
		"mneq.mneq012",
		"mneq.mneq022",
		"mneq.mneq202",
		"mneq.mneq220",
		"mneq.mneq211",
		"mneq.mneq121",
		"mneq.mneq112",
		]

meqOrder = [0, 1, 1, 1, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4]

Q = sp.Matrix([
	[1, 0, 0, 0],
	[0, 1, 0, 0],
	[0, 0, 1, 0],
	[0, 0, 0, 1],
	[sp.Rational(1, 3), 0, 0, 0],
	[sp.Rational(1, 3), 0, 0, 0],
	[sp.Rational(1, 3), 0, 0, 0],
	[0, 0, 0, 0],
	[0, 0, 0, 0],
	[0, 0, 0, 0],
	[0, 0, 0, 0],
	[0, 0, sp.Rational(1, 3), 0],
	[0, 0, 0, sp.Rational(1, 3)],
	[0, sp.Rational(1, 3), 0, 0],
	[0, 0, 0, sp.Rational(1, 3)],
	[0, sp.Rational(1, 3), 0, 0],
	[0, 0, sp.Rational(1, 3), 0],
	[sp.Rational(1, 9), 0, 0, 0],
	[sp.Rational(1, 9), 0, 0, 0],
	[sp.Rational(1, 9), 0, 0, 0],
	[0, 0, 0, 0],
	[0, 0, 0, 0],
	[0, 0, 0, 0],
])

Qu = sp.Matrix([
	[0, 0, 0],
	[1, 0, 0],
	[0, 1, 0],
	[0, 0, 1],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, sp.Rational(1, 3), 0],
	[0, 0, sp.Rational(1, 3)],
	[sp.Rational(1, 3), 0, 0],
	[0, 0, sp.Rational(1, 3)],
	[sp.Rational(1, 3), 0, 0],
	[0, sp.Rational(1, 3), 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
	[0, 0, 0],
])

Qrho = sp.Matrix([
	[1],
	[0],
	[0],
	[0],
	[sp.Rational(1, 3)],
	[sp.Rational(1, 3)],
	[sp.Rational(1, 3)],
	[0],
	[0],
	[0],
	[0],
	[0],
	[0],
	[0],
	[0],
	[0],
	[0],
	[sp.Rational(1, 9)],
	[sp.Rational(1, 9)],
	[sp.Rational(1, 9)],
	[0],
	[0],
	[0],
])

def sympyToCppStrings(M, bracketsEverywhere = False):
	result = []
	for row in M.tolist():
		new_row = []
		for x in row:
			s = str(x)
			if "/" in s:
				num, den = s.split("/")
				s = f"({num}.f/{den}.f)"
			elif s not in ["0", "1", "-1"] or bracketsEverywhere:
				# make integers explicit floats if desired
				s = f"({s}.f)"
			new_row.append(s)
		result.append(new_row)
	return result

def getBCdata(normal):
	fk = []
	fu = []

	cxyz = np.vstack((np.array(cx), np.array(cy), np.array(cz))).T
	identifier = np.min(cxyz * normal, axis=1)
	fkIndexes = np.where(identifier >= 0)[0]
	fuIndexes = np.where(identifier < 0)[0]
	for i in fkIndexes:
		fk.append(f[i])
	for i in fuIndexes:
		fu.append(f[i])

	mfk = []
	mfu = []

	def getMoment(mfk, mfu, abc):
		a, b, c = int(abc[0]), int(abc[1]), int(abc[2])
		cResult = np.array(cx, dtype=int)**a * np.asarray(cy, dtype=int)**b * np.asarray(cz, dtype=int)**c
		mfkRow = (cResult[fkIndexes]).tolist()
		mfk.append(mfkRow)
		mfuRow = (cResult[fuIndexes]).tolist()
		mfu.append(mfuRow)

	for abc in abcs:
		getMoment(mfk, mfu, abc)
		
	mfk = sp.Matrix(mfk)
	mfu = sp.Matrix(mfu)

	### MBBC
	rowsToKeep = [0]
	i = 1
	while len(rowsToKeep) < len(fu):
		if i >= len(mfu):
			print("getChosenMoments Error: Ran out of independent groups")
			return None
		previousRank = mfu.row(rowsToKeep).rank()
		attemptedRank = mfu.row(rowsToKeep + [i]).rank()
		if attemptedRank > previousRank:
			rowsToKeep.append(i)
		i += 1
	identityMatrix = sp.eye(23)
	S =  identityMatrix.row(rowsToKeep)
	
	return fk, fu, mfk, mfu, S

def applyMBBC(index, normal, fk, fu, inv, Sm, Smneq, Smfk):
	lines = []
	normalCode = (normal[0] + 5) * 100 + (normal[1] + 5) * 10 + (normal[2] + 5)
	if index == 0:
		lines.append("__host__ __device__ void applyMBBC(")
		lines.append("	const int &outerNormalX, const int &outerNormalY, const int &outerNormalZ,")
		lines.append("	BCStruct &BC,")
		lines.append("	MneqStruct &mneq,")
		lines.append("	float (&f)[27]")
		lines.append(")")
		lines.append("{")
		lines.append("	const float rho = BC.dRho + 1.f;")
		lines.append("	const float &ux = BC.ux;")
		lines.append("	const float &uy = BC.uy;")
		lines.append("	const float &uz = BC.uz;")
		lines.append("\t")
		lines.append("	const int normalCode = (outerNormalX + 5) * 100 + (outerNormalY + 5) * 10 + (outerNormalZ + 5);")
		lines.append("	if ( normalCode == " + str(normalCode) + " )")
	else:
		lines.append("	else if ( normalCode == " + str(normalCode) + " )")
	lines.append("	{")
	lines.append("		// Multiply S Mfk fk")
	for i, row in enumerate(Smfk):
		line = "		const float smf" + str(i) + " ="
		for j, multiplier in enumerate(row):
			if multiplier == 0:
				continue
			if multiplier == 1:
				line += " + " + fk[j]
			elif multiplier == -1:
				line += " - " + fk[j]
		if line[-1] == "=":
			line += " 0.f;"
		else:
			line += ";"
		lines.append(line)
		
	lines.append("		// Calculate equilibrium moments and add mneq correction")
	for i, moment in enumerate(Sm):
		line = "		const float m" + str(i) + " = "
		line += moment
		if Smneq[i] != "0.f":
			line += " + "
			line += Smneq[i]
		line += ";"
		lines.append(line)
		
	lines.append("		// Subtract Sm - S Mfk fk")
	for i, moment in enumerate(Sm):
		line = "		const float s" + str(i) + " = "
		line += "m" + str(i) + " - smf" + str(i) + ";"
		lines.append(line)

	lines.append("		// Multiply (S Mfu)^-1 * Smf to get unknown distributions")
	for i, unknown in enumerate(fu):
		line = "		" + unknown + " ="
		for j, multiplier in enumerate(inv[i]):
			if multiplier == "0":
				continue
			elif multiplier == "1":
				line += " + s" + str(j)
				continue
			elif multiplier == "-1":
				line += " - s" + str(j)
				continue
			else:
				line += " + "
				line += multiplier
				line += " * "
				line += "s" + str(j)
		if line[-1] == "=":
			line += " 0.f"
		line += ";"
		lines.append(line)
	lines.append("	}")
	
	return lines


os.makedirs("results", exist_ok=True)

allNormals = [	[1,0,0], [0,1,0], [0,0,1], [-1,0,0], [0,-1,0], [0,0,-1],
				[0,1,1], [1,0,1], [1,1,0], [0,-1,-1], [-1,0,-1], [-1,-1,0],
				[0,1,-1], [1,0,-1], [1,-1,0], [0,-1,1], [-1,0,1], [-1,1,0],
				[1,1,1], [-1,-1,-1], 
				[-1,1,1], [1,-1,1], [1,1,-1], [1,-1,-1], [-1,1,-1], [-1,-1,1] ]

#### applyMBBC
allLines = []
for index, normal in enumerate(allNormals):
	fk, fu, mfk, mfu, S = getBCdata(normal)
	for i, fi in enumerate(fk):
		match = re.search(r"\d+", fi)
		number = int(match.group())
		fk[i] = "f[" + str(number) + "]"
	for i, fi in enumerate(fu):
		match = re.search(r"\d+", fi)
		number = int(match.group())
		fu[i] = "f[" + str(number) + "]"
		
	inv = (S * mfu).inv()
	
	inv = sympyToCppStrings(inv)
	
	Sm = []
	for row in S.tolist():
		Sm.append(meq[row.index(1)])
	
	Smneq = []
	for row in S.tolist():
		Smneq.append(mneq[row.index(1)])
	
	Smfk = (S * mfk).tolist()
	
	allLines += applyMBBC(index, normal, fk, fu, inv, Sm, Smneq, Smfk)
allLines.append("}")
with open("results/applyMBBC.h", "w") as file:
	file.write("\n".join(allLines) + "\n")

"""
#### Latex Tables
normal = [1, -1, 1]
fk, fu, mfk, mfu, S = getBCdata(normal)
latexCode = getLatex(f, normal, fk, fu, mfk, mfu, S)
"""
