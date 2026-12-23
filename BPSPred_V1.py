import re
import os
import math
import shutil
import joblib
import requests
import peptides
import tempfile
import subprocess
import numpy as np
import pandas as pd
from PIL import Image
from io import BytesIO
import streamlit as st
from rdkit import Chem
from pathlib import Path
from rasar import ra_similarity
from mordred import Calculator, descriptors
from rdkit.Chem import rdFingerprintGenerator
from descriptor_calculator import calculate_all_descriptors

#inputs
inps = joblib.load("inputsmod1.joblib")
inps1 = joblib.load("inputmod1.joblib")
imgs = joblib.load("images.joblib")

selected_features = joblib.load("selected_featuresmod2.joblib")

img1 = Image.open(BytesIO(imgs["image1"]))
img2 = Image.open(BytesIO(imgs["image2"]))

proinf_data = joblib.load("data_viewmod2.joblib")

training_dataset = joblib.load("train_datamod2.joblib")

training_descriptors = training_dataset.iloc[:, 1:-1]

modelmod2 = joblib.load("modelmod2.joblib")

proinf_tr = proinf_data["tr"]
proinf_val = proinf_data["va"]
proinf_te = proinf_data["te"]

#cytotoxicity
cyt_tr = inps[0]
cyt_te = inps[1]
ecfp_cyt = inps[7]
cyt_d = inps[9]
cytm = inps[12]
#cell death
cdh_tr = inps[2]
cdh_te = inps[3]
ecfp_cd = inps[8]
cd_d = inps[10]
cdm = inps[13]
#hemolysis
hem_tr = inps[4]
hem_te = inps[5]
ecfp_hem = inps1[0]
hem_d = inps[11]
hemm = inps[14]
#AAi values
desc_df = inps[6]

tr_cyto = cyt_tr
te_cyto = cyt_te

tr_hemo = hem_tr
te_hemo = hem_te

tr_cell = cdh_tr
te_cell = cdh_te

#similarity calculation for AD
def ecfp4_calculator(smiles_list):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
    cal_fp = []
    for smi in smiles_list:
        mol = Chem.MolFromSequence(smi)
        if mol is not None:
            fp = generator.GetFingerprint(mol)
            cal_fp.append(list(fp))
        else:
            cal_fp.append([None] * 4096)

    columns = [f"ECFP4_{i+1}" for i in range(4096)]
    cal_fp_df = pd.DataFrame(cal_fp, index=smiles_list, columns=columns)
    return cal_fp_df

def data_sort(frame, id):#id is the index of the new data frame
    df_val = pd.DataFrame(frame.apply(lambda row: [x[1] for x in sorted(zip(frame.columns, row), 
                                                                        key=lambda x: x[1], reverse=True)], 
                                                                        axis=1).tolist(), index=id)
    
    return df_val

def ad_analysis(df1_des, df2_des):
    print(df1_des.shape, df2_des.shape)
    sim = ra_similarity(df1_des, df2_des).similarity_calculation(method="Tanimoto Coefficient")
    sort_val = data_sort(sim, id=df2_des.index)
    sort_val1 = sort_val.iloc[:,0]
    AD_category = pd.Series(
            np.where(sort_val1 > 0.7, "Inside AD", "Outside AD"),
            index=sort_val1.index
        )
    return AD_category


#Descriptor calculation
def DDE_calculator(fastas, **kw):
    AA = kw['order'] if kw['order'] is not None else 'ACDEFGHIKLMNPQRSTVWY'
    myCodons = {
        'A': 4, 'C': 2, 'D': 2, 'E': 2, 'F': 2,
        'G': 4, 'H': 2, 'I': 3, 'K': 2, 'L': 6,
        'M': 1, 'N': 2, 'P': 4, 'Q': 2, 'R': 6,
        'S': 6, 'T': 4, 'V': 4, 'W': 1, 'Y': 2
    }
    encodings = []
    diPeptides = ['DDE_' + aa1 + aa2 for aa1 in AA for aa2 in AA]
    header = ['Sequence'] + diPeptides
    encodings.append(header)
    rawPairs = [aa1 + aa2 for aa1 in AA for aa2 in AA]
    myTM = []
    for pair in rawPairs:
        myTM.append(
            (myCodons[pair[0]] / 61) *
            (myCodons[pair[1]] / 61)
        )

    AADict = {}
    for i in range(len(AA)):
        AADict[AA[i]] = i

    for seq in fastas:
        sequence = re.sub('-', '', str(seq).upper())

        code = [sequence]
        tmpCode = [0] * 400

        for j in range(len(sequence) - 1):
            tmpCode[
                AADict[sequence[j]] * 20 +
                AADict[sequence[j + 1]]
            ] += 1

        if sum(tmpCode) != 0:
            tmpCode = [i / sum(tmpCode) for i in tmpCode]

        myTV = []
        for j in range(len(myTM)):
            myTV.append(
                myTM[j] *
                (1 - myTM[j]) /
                (len(sequence) - 1)
            )

        for j in range(len(tmpCode)):
            tmpCode[j] = (
                tmpCode[j] - myTM[j]
            ) / math.sqrt(myTV[j])

        code = code + tmpCode
        encodings.append(code)
    return encodings

def calculate_descriptors(sequence, operator):
    amino_acids = list(sequence)
    amino_acids = [aa for aa in amino_acids if aa in desc_df.columns]
    if len(amino_acids) == 0:
        return (
            pd.Series(dtype=float),
            pd.Series(dtype=float),
            pd.Series(dtype=float)
        )
    selected = desc_df[amino_acids]

    # Average
    if operator == "Avg":
        descriptor = selected.mean(axis=1)
    return descriptor

def aa_desc_calculator(sequences):
    results = []
    for seq in sequences:
        val = calculate_descriptors(seq, operator="Avg")
        row = val.to_dict()
        results.append(row)

    df = pd.DataFrame(results, index=sequences)
    df.columns = desc_df.iloc[:, 0].values.tolist()
    return df

def peptide_desc_calculator(sequences: list):
    all_desc = []
    for s in sequences:
        pep = peptides.Peptide(s)
        desc = pep.descriptors()
        all_desc.append(desc)
    df1 = pd.DataFrame(all_desc, index=sequences)
    return df1


def mordred_desc_cal(sequence: list):
    calc = Calculator(descriptors, ignore_3D=True)
    cal_des = []
    for i in sequence:
        mol = Chem.MolFromSequence(i)
        all_descriptors_dict = calc(mol).asdict()
        cal_des.append(all_descriptors_dict)
    mordred_desc_df = pd.DataFrame(cal_des, index=sequence)
    return mordred_desc_df


def ddor(sequences, residue):
    residue = residue.upper()
    if len(residue) != 1:
        raise ValueError("residue must be a single amino-acid letter")
    values = []
    for sequence in sequences:
        sequence = sequence.upper()
        positions = [
            pos for pos, char in enumerate(sequence)
            if char == residue
        ]
        if not positions:
            values.append(0)
            continue
        distances = []
        for i in range(len(positions) - 1):
            distances.append(
                positions[i + 1] - positions[i] - 1
            )
        distances.insert(0, positions[0])
        distances.append(
            len(sequence) - 1 - positions[-1]
        )
        denominator = sum(distances) + 1
        numerator = sum(d ** 2 for d in distances)
        ddor_value = numerator / denominator
        values.append(round(ddor_value, 2))
    return pd.DataFrame({
        f"DDR_{residue}": values
    }, index=sequences)

# Parameters
maxlag = 1
weight = 0.1

# Amino Acid Order
AALetter = [
    "A", "R", "N", "D", "C", "E", "Q", "G", "H", "I",
    "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V"
]

_Distance1 = {"GW":0.923, "GV":0.464, "GT":0.272, "GS":0.158, "GR":1.0, "GQ":0.467, "GP":0.323, "GY":0.728, "GG":0.0, 
              "GF":0.727, "GE":0.807, "GD":0.776, "GC":0.312, "GA":0.206, "GN":0.381, "GM":0.557, "GL":0.591, "GK":0.894, 
              "GI":0.592, "GH":0.769, "ME":0.879, "MD":0.932, "MG":0.569, "MF":0.182, "MA":0.383, "MC":0.276, "MM":0.0, 
              "ML":0.062, "MN":0.447, "MI":0.058, "MH":0.648, "MK":0.884, "MT":0.358, "MW":0.391, "MV":0.12, "MQ":0.372, 
              "MP":0.285, "MS":0.417, "MR":1.0, "MY":0.255, "FP":0.42, "FQ":0.459, "FR":1.0, "FS":0.548, "FT":0.499, 
              "FV":0.252, "FW":0.207, "FY":0.179, "FA":0.508, "FC":0.405, "FD":0.977, "FE":0.918, "FF":0.0, "FG":0.69, 
              "FH":0.663, "FI":0.128, "FK":0.903, "FL":0.131, "FM":0.169, "FN":0.541, "SY":0.615, "SS":0.0, "SR":1.0, 
              "SQ":0.358, "SP":0.181, "SW":0.827, "SV":0.342, "ST":0.174, "SK":0.883, "SI":0.478, "SH":0.718, "SN":0.289, 
              "SM":0.44, "SL":0.474, "SC":0.185, "SA":0.1, "SG":0.17, "SF":0.622, "SE":0.812, "SD":0.801, "YI":0.23, 
              "YH":0.678, "YK":0.904, "YM":0.268, "YL":0.219, "YN":0.512, "YA":0.587, "YC":0.478, "YE":0.932, "YD":1.0, 
              "YG":0.782, "YF":0.202, "YY":0.0, "YQ":0.404, "YP":0.444, "YS":0.612, "YR":0.995, "YT":0.557, "YW":0.244, 
              "YV":0.328, "LF":0.139, "LG":0.596, "LD":0.944, "LE":0.892, "LC":0.296, "LA":0.405, "LN":0.452, "LL":0.0, 
              "LM":0.062, "LK":0.893, "LH":0.653, "LI":0.013, "LV":0.133, "LW":0.341, "LT":0.397, "LR":1.0, "LS":0.443, 
              "LP":0.309, "LQ":0.376, "LY":0.205, "RT":0.808, "RV":0.914, "RW":1.0, "RP":0.796, "RQ":0.668, "RR":0.0, 
              "RS":0.86, "RY":0.859, "RD":0.305, "RE":0.225, "RF":0.977, "RG":0.928, "RA":0.919, "RC":0.905, "RL":0.92, 
              "RM":0.908, "RN":0.69, "RH":0.498, "RI":0.929, "RK":0.141, "VH":0.649, "VI":0.135, "EM":0.83, "EL":0.854, 
              "EN":0.599, "EI":0.86, "EH":0.406, "EK":0.143, "EE":0.0, "ED":0.133, "EG":0.779, "EF":0.932, "EA":0.79, 
              "EC":0.788, "VM":0.12, "EY":0.837, "VN":0.38, "ET":0.682, "EW":1.0, "EV":0.824, "EQ":0.598, "EP":0.688, 
              "ES":0.726, "ER":0.234, "VP":0.212, "VQ":0.339, "VR":1.0, "VT":0.305, "VW":0.472, "KC":0.871, "KA":0.889, 
              "KG":0.9, "KF":0.957, "KE":0.149, "KD":0.279, "KK":0.0, "KI":0.899, "KH":0.438, "KN":0.667, "KM":0.871, 
              "KL":0.892, "KS":0.825, "KR":0.154, "KQ":0.639, "KP":0.757, "KW":1.0, "KV":0.882, "KT":0.759, "KY":0.848, 
              "DN":0.56, "DL":0.841, "DM":0.819, "DK":0.249, "DH":0.435, "DI":0.847, "DF":0.924, "DG":0.697, "DD":0.0, 
              "DE":0.124, "DC":0.742, "DA":0.729, "DY":0.836, "DV":0.797, "DW":1.0, "DT":0.649, "DR":0.295, "DS":0.667, 
              "DP":0.657, "DQ":0.584, "QQ":0.0, "QP":0.272, "QS":0.461, "QR":1.0, "QT":0.389, "QW":0.831, "QV":0.464, 
              "QY":0.522, "QA":0.512, "QC":0.462, "QE":0.861, "QD":0.903, "QG":0.648, "QF":0.671, "QI":0.532, "QH":0.765, 
              "QK":0.881, "QM":0.505, "QL":0.518, "QN":0.181, "WG":0.829, "WF":0.196, "WE":0.931, "WD":1.0, "WC":0.56, 
              "WA":0.658, "WN":0.631, "WM":0.344, "WL":0.304, "WK":0.892, "WI":0.305, "WH":0.678, "WW":0.0, "WV":0.418, 
              "WT":0.638, "WS":0.689, "WR":0.968, "WQ":0.538, "WP":0.555, "WY":0.204, "PR":1.0, "PS":0.196, "PP":0.0, 
              "PQ":0.228, "PV":0.244, "PW":0.72, "PT":0.161, "PY":0.481, "PC":0.179, "PA":0.22, "PF":0.515, "PG":0.376, 
              "PD":0.852, "PE":0.831, "PK":0.875, "PH":0.696, "PI":0.363, "PN":0.231, "PL":0.357, "PM":0.326, "CK":0.887, 
              "CI":0.304, "CH":0.66, "CN":0.324, "CM":0.277, "CL":0.301, "CC":0.0, "CA":0.114, "CG":0.32, "CF":0.437, 
              "CE":0.838, "CD":0.847, "CY":0.457, "CS":0.176, "CR":1.0, "CQ":0.341, "CP":0.157, "CW":0.639, "CV":0.167, 
              "CT":0.233, "IY":0.213, "VA":0.275, "VC":0.165, "VD":0.9, "VE":0.867, "VF":0.269, "VG":0.471, "IQ":0.383, 
              "IP":0.311, "IS":0.443, "IR":1.0, "VL":0.134, "IT":0.396, "IW":0.339, "IV":0.133, "II":0.0, "IH":0.652, 
              "IK":0.892, "VS":0.322, "IM":0.057, "IL":0.013, "VV":0.0, "IN":0.457, "IA":0.403, "VY":0.31, "IC":0.296, 
              "IE":0.891, "ID":0.942, "IG":0.592, "IF":0.134, "HY":0.821, "HR":0.697, "HS":0.865, "HP":0.777, "HQ":0.716, 
              "HV":0.831, "HW":0.981, "HT":0.834, "HK":0.566, "HH":0.0, "HI":0.848, "HN":0.754, "HL":0.842, "HM":0.825, 
              "HC":0.836, "HA":0.896, "HF":0.907, "HG":1.0, "HD":0.629, "HE":0.547, "NH":0.78, "NI":0.615, "NK":0.891, 
              "NL":0.603, "NM":0.588, "NN":0.0, "NA":0.424, "NC":0.425, "ND":0.838, "NE":0.835, "NF":0.766, "NG":0.512, 
              "NY":0.641, "NP":0.266, "NQ":0.175, "NR":1.0, "NS":0.361, "NT":0.368, "NV":0.503, "NW":0.945, "TY":0.596, 
              "TV":0.345, "TW":0.816, "TT":0.0, "TR":1.0, "TS":0.185, "TP":0.159, "TQ":0.322, "TN":0.315, "TL":0.453, 
              "TM":0.403, "TK":0.866, "TH":0.737, "TI":0.455, "TF":0.604, "TG":0.312, "TD":0.83, "TE":0.812, "TC":0.261, 
              "TA":0.251, "AA":0.0, "AC":0.112, "AE":0.827, "AD":0.819, "AG":0.208, "AF":0.54, "AI":0.407, "AH":0.696, 
              "AK":0.891, "AM":0.379, "AL":0.406, "AN":0.318, "AQ":0.372, "AP":0.191, "AS":0.094, "AR":1.0, "AT":0.22, 
              "AW":0.739, "AV":0.273, "AY":0.552, "VK":0.889 }

# Grantham Distance Matrix
_Distance2 = {"AA":0, "AR":112, "AN":111, "AD":126, "AC":195, "AQ":91, "AE":107, "AG":60, "AH":86, "AI":94, "AL":96, "AK":106, 
              "AM":84, "AF":113, "AP":27, "AS":99, "AT":58, "AW":148, "AY":112, "AV":64, "RA":112, "RR":0, "RN":86, "RD":96, 
              "RC":180, "RQ":43, "RE":54, "RG":125, "RH":29, "RI":97, "RL":102, "RK":26, "RM":91, "RF":97, "RP":103, "RS":110, 
              "RT":71, "RW":101, "RY":77, "RV":96, "NA":111, "NR":86, "NN":0, "ND":23, "NC":139, "NQ":46, "NE":42, "NG":80, 
              "NH":68, "NI":149, "NL":153, "NK":94, "NM":142, "NF":158, "NP":91, "NS":46, "NT":65, "NW":174, "NY":143, "NV":133, 
              "DA":126, "DR":96, "DN":23, "DD":0, "DC":154, "DQ":61, "DE":45, "DG":94, "DH":81, "DI":168, "DL":172, "DK":101, 
              "DM":160, "DF":177, "DP":108, "DS":65, "DT":85, "DW":181, "DY":160, "DV":152, "CA":195, "CR":180, "CN":139, "CD":154, 
              "CC":0, "CQ":154, "CE":170, "CG":159, "CH":174, "CI":198, "CL":198, "CK":202, "CM":196, "CF":205, "CP":169, "CS":112, 
              "CT":149, "CW":215, "CY":194, "CV":192, "QA":91, "QR":43, "QN":46, "QD":61, "QC":154, "QQ":0, "QE":29, "QG":87, 
              "QH":24, "QI":109, "QL":113, "QK":53, "QM":101, "QF":116, "QP":76, "QS":68, "QT":42, "QW":130, "QY":99, "QV":96, 
              "EA":107, "ER":54, "EN":42, "ED":45, "EC":170, "EQ":29, "EE":0, "EG":98, "EH":40, "EI":134, "EL":138, "EK":56, "EM":126, 
              "EF":140, "EP":93, "ES":80, "ET":65, "EW":152, "EY":122, "EV":121, "GA":60, "GR":125, "GN":80, "GD":94, "GC":159, 
              "GQ":87, "GE":98, "GG":0, "GH":98, "GI":135, "GL":138, "GK":127, "GM":127, "GF":153, "GP":42, "GS":56, "GT":59, "GW":184, 
              "GY":147, "GV":109, "HA":86, "HR":29, "HN":68, "HD":81, "HC":174, "HQ":24, "HE":40, "HG":98, "HH":0, "HI":94, "HL":99, "HK":32, 
              "HM":87, "HF":100, "HP":77, "HS":89, "HT":47, "HW":115, "HY":83, "HV":84, "IA":94, "IR":97, "IN":149, "ID":168, "IC":198, "IQ":109, 
              "IE":134, "IG":135, "IH":94, "II":0, "IL":5, "IK":102, "IM":10, "IF":21, "IP":95, "IS":142, "IT":89, "IW":61, "IY":33, "IV":29, "LA":96, 
              "LR":102, "LN":153, "LD":172, "LC":198, "LQ":113, "LE":138, "LG":138, "LH":99, "LI":5, "LL":0, "LK":107, "LM":15, "LF":22, "LP":98, 
              "LS":145, "LT":92, "LW":61, "LY":36, "LV":32, "KA":106, "KR":26, "KN":94, "KD":101, "KC":202, "KQ":53, "KE":56, "KG":127, "KH":32, 
              "KI":102, "KL":107, "KK":0, "KM":95, "KF":102, "KP":103, "KS":121, "KT":78, "KW":110, "KY":85, "KV":97, "MA":84, "MR":91, "MN":142, 
              "MD":160, "MC":196, "MQ":101, "ME":126, "MG":127, "MH":87, "MI":10, "ML":15, "MK":95, "MM":0, "MF":28, "MP":87, "MS":135, "MT":81, 
              "MW":67, "MY":36, "MV":21, "FA":113, "FR":97, "FN":158, "FD":177, "FC":205, "FQ":116, "FE":140, "FG":153, "FH":100, "FI":21, "FL":22, 
              "FK":102, "FM":28, "FF":0, "FP":114, "FS":155, "FT":103, "FW":40, "FY":22, "FV":50, "PA":27, "PR":103, "PN":91, "PD":108, "PC":169, 
              "PQ":76, "PE":93, "PG":42, "PH":77, "PI":95, "PL":98, "PK":103, "PM":87, "PF":114, "PP":0, "PS":74, "PT":38, "PW":147, "PY":110, "PV":68, 
              "SA":99, "SR":110, "SN":46, "SD":65, "SC":112, "SQ":68, "SE":80, "SG":56, "SH":89, "SI":142, "SL":145, "SK":121, "SM":135, "SF":155, "SP":74, 
              "SS":0, "ST":58, "SW":177, "SY":144, "SV":124, "TA":58, "TR":71, "TN":65, "TD":85, "TC":149, "TQ":42, "TE":65, "TG":59, "TH":47, "TI":89, "TL":92, 
              "TK":78, "TM":81, "TF":103, "TP":38, "TS":58, "TT":0, "TW":128, "TY":92, "TV":69, "WA":148, "WR":101, "WN":174, "WD":181, "WC":215, "WQ":130, 
              "WE":152, "WG":184, "WH":115, "WI":61, "WL":61, "WK":110, "WM":67, "WF":40, "WP":147, "WS":177, "WT":128, "WW":0, "WY":37, "WV":88, "YA":112, "YR":77, 
              "YN":143, "YD":160, "YC":194, "YQ":99, "YE":122, "YG":147, "YH":83, "YI":33, "YL":36, "YK":85, "YM":36, "YF":22, "YP":110, "YS":144, "YT":92, "YW":37, 
              "YY":0, "YV":55, "VA":64, "VR":96, "VN":133, "VD":152, "VC":192, "VQ":96, "VE":121, "VG":109, "VH":84, "VI":29, "VL":32, "VK":97, "VM":21, "VF":50, 
              "VP":68, "VS":124, "VT":69, "VW":88, "VY":55, "VV":0}

def GetSequenceOrderCouplingNumber(
    ProteinSequence,
    d=1,
    distancematrix=None
):
    NumProtein = len(ProteinSequence)
    tau = 0.0

    for i in range(NumProtein - d):
        temp1 = ProteinSequence[i]
        temp2 = ProteinSequence[i + d]
        tau += math.pow(
            distancematrix[temp1 + temp2],
            2
        )
    return tau

def GetAAComposition(ProteinSequence):
    LengthSequence = len(ProteinSequence)
    Result = {}
    for i in AALetter:
        Result[i] = (
            float(ProteinSequence.count(i)) / LengthSequence
        )
    return Result

def GetQuasiSequenceOrder(
    ProteinSequence,
    maxlag=1,
    weight=0.05,
    distancematrix=None,
    prefix='QSOSW'
):

    rightpart = []
    for i in range(maxlag):

        rightpart.append(
            GetSequenceOrderCouplingNumber(
                ProteinSequence,
                i + 1,
                distancematrix
            )
        )

    AAC = GetAAComposition(ProteinSequence)
    temp = 1 + weight * sum(rightpart)
    Result = {}

    # First 20 descriptors
    for aa in AALetter:
        Result[prefix + '_' + aa] = AAC[aa] / temp

    # Lag descriptors
    for index in range(maxlag):

        Result[prefix + '_lag' + str(index + 1)] = (
            weight * rightpart[index] / temp
        )
    return Result

def socn_qso_desc_calculator(sequences):
    all_results = []
    for seq in sequences:
        seq = str(seq).strip().upper()
        result = {}

        # SOCN - Schneider-Wrede
        for lag in range(1, maxlag + 1):
            result['SOCNSW_lag' + str(lag)] = (
                GetSequenceOrderCouplingNumber(
                    seq,
                    d=lag,
                    distancematrix=_Distance1
                )
            )

        # SOCN - Grantham
        for lag in range(1, maxlag + 1):
            result['SOCNGM_lag' + str(lag)] = (
                GetSequenceOrderCouplingNumber(
                    seq,
                    d=lag,
                    distancematrix=_Distance2
                )
            )

        # QSO - Schneider-Wrede
        qso_sw = GetQuasiSequenceOrder(
            seq,
            maxlag=maxlag,
            weight=weight,
            distancematrix=_Distance1,
            prefix='QSOSW'
        )

        # QSO - Grantham
        qso_gm = GetQuasiSequenceOrder(
            seq,
            maxlag=maxlag,
            weight=weight,
            distancematrix=_Distance2,
            prefix='QSOGM'
        )
        result.update(qso_sw)
        result.update(qso_gm)
        all_results.append(result)
    df = pd.DataFrame(all_results, index=sequences)
    return df

#Cytotoxic columns
cyt_des = ["ATSC3se", "SVGER5",	"OOBM850104",	"MEEJ800101",	"DDE_LN",	"DDE_LS",	"ROBB760107",	
           "CIC2",	"FilterItLogS",	"AATSC1m",	"AATS0s",	"WILM950104",	"ATSC1d",	"DDR_A",	"ProtFP5",	
           "SVGER8", "RACS820114",	"DDE_EW",	"DDE_FG",	"EState_VSA3",	"DDE_YA"]

#Cell-death columns
cdh_des = ["SlogP_VSA4",	"LEVM760103",	"DDE_EI",	"DDE_LT",	"ZIMJ680101",	"DDE_TL",	"EState_VSA2",
           "SOCNGM_lag1",	"ROBB760101",	"CHAM820102",	"NAKH900104",	"DDE_AR"]

#Hemolysis columns
hem_des = ["MEIH800103",	"FASG890101",	"PEOE_VSA6",	"Xc-3dv",	"PRIN1",	"NISK860101",	"CORJ870106",	"KRIW710101",	
           "NADH010104",	"CORJ870101",	"ATSC3v",	"KRIW790101",	"ATSC6dv",	"MEEJ810102",	"AATSC3v",	"OOBM850105",	"SlogP_VSA4",	
           "CHAM820102",	"Xpc-5dv",	"BROC820102",	"BIOV880102",	"ATSC6i",	"GUOD860101",	"PONP800107",	"ROBB790101",	"GRAR740102",	
           "PONP800102",	"ATSC8i",	"FUKS010104",	"HOPA770101",	"ATSC7Z",	"DDE_KG",	"PARJ860101",	"ATSC5Z",	
           "WILM950101",	"ATSC6pe",	"SOCNSW_lag1",	"ZHOH040103"]


def descriptor_calculator(sequences: list, type:str):
    dde = DDE_calculator(sequences, order='ACDEFGHIKLMNPQRSTVWY')
    dde_df = pd.DataFrame(dde[1:], columns=dde[0], index=sequences)
    aa_desc = aa_desc_calculator(sequences)
    pep_desc = peptide_desc_calculator(sequences)
    mordred_desc = mordred_desc_cal (sequences)
    ddr_a = ddor(sequences, residue='A')
    socn = socn_qso_desc_calculator(sequences)

    final_df = pd.concat([dde_df, aa_desc, pep_desc,  mordred_desc, ddr_a, socn], axis=1)
    if type == "cyt":
        df = final_df[cyt_des].copy()
    if type == "hem":
        df = final_df[hem_des].copy()
    if type == "cdh":
        df = final_df[cdh_des].copy()
    return df

def standerdization(df1, df2):
    avg = df1.mean()
    stdev = df1.std()
    std_df1 = (df1 - avg) / stdev
    std_df2 = (df2 - avg) / stdev
    return std_df1, std_df2

# CUSTOM CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background: #ffffff;
}
.home-title {
    font-size: 50px;
    font-weight: 850;
    letter-spacing: -1.4px;
    margin: 0;
    color: #000;

    animation: slideFromRight 1.2s ease-out forwards;
}

.home-title .bps {
    color: #062b55;
}

.home-title .pred {
    color: #009fc2;
}

@keyframes slideFromRight {
    0% {
        opacity: 0;
        transform: translateX(120px);
    }

    100% {
        opacity: 1;
        transform: translateX(0);
    }
}

/* ============================================================
   MAIN CONTAINER
   ============================================================ */
.main .block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

/* ============================================================
   Navigation
   ============================================================ */
section[data-testid="stSidebar"] .stRadio > label {
display: none;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
    display: flex;
    flex-direction: column;
    gap: 5px;
    width: 100%;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label {
    width: 100%;
    box-sizing: border-box;
    background: transparent;
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 10px 14px;
    margin: 0;
    color: #EEF5FA;
    font-size: 14px;
    font-weight: 600;
}

/* ============================================================
   Hover
   ============================================================ */

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:hover {
    background: transparent;
    border-color: transparent;
    color: #07345f !important;
}

/* ============================================================
   Selected page
   ============================================================ */

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] > label:has(input:checked) {
    background: #ffffff;
    border: 1px solid #d2e8ef;
    color: #07345f !important;
    font-weight: 700;
    box-shadow: 0 2px 8px rgba(7,62,91,0.06);
}

/* ============================================================
   SIDEBAR INFORMATION
   ============================================================ */
.sidebar-info {
    background: #f5fcff;
    border: 1px solid #cdebf4;
    border-radius: 13px;
    padding: 14px;
    margin-top: 15px;
    color: #587284;
    font-size: 11px;
    line-height: 1.55;
}
.sidebar-info strong {
    color: #009fc2;
}

/* ============================================================
   TOP HOME HEADER
   ============================================================ */
.home-header {
    display: flex;
    align-items: center;
    gap: 22px;
    padding: 8px 0 20px 0;
}
.home-logo {
    width: 105px;
    height: 105px;
    object-fit: contain;
}
.home-title {
    font-size: 50px;
    font-weight: 850;
    letter-spacing: -1.4px;
    margin: 0;
    color: #000000;
}
.home-title .bps {
    color: #062b55;
}
.home-title .pred {
    color: #009fc2;
}
.home-subtitle {
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
    text-align: justify;
    font-size: 22px;
    line-height: 1.7;
    margin: 0;
}

/* ============================================================
   HERO
   ============================================================ */
.hero {
    border-radius: 22px;
    padding: 30px 34px;
    background:
        linear-gradient(
            110deg,
            #061a35 0%,
            #083b6c 55%,
            #008fa7 100%
        );
    box-shadow:
        0 12px 35px rgba(3, 40, 75, 0.17);
    margin-bottom: 25px;
    position: relative;
    overflow: hidden;
}
.hero:after {
    content: "";
    position: absolute;
    width: 250px;
    height: 250px;
    border-radius: 50%;
    right: -80px;
    top: -120px;
    border: 1px solid rgba(66,235,255,0.25);
    box-shadow:
        0 0 0 30px rgba(66,235,255,0.03),
        0 0 0 60px rgba(66,235,255,0.025);
}
.hero-title {
    color: white;
    font-size: 29px;
    font-weight: 800;
    margin-bottom: 8px;
}
.hero-title span {
    color: #45eaff;
}
.hero-text {
    color: #d7f5fb;
    font-size: 14px;
    line-height: 1.65;
    max-width: 900px;
}

/* ============================================================
   SECTION TITLES
   ============================================================ */
.section-title {
    font-size: 35px;
    font-weight: 800;
    color: #07345f;
    margin-bottom: 5px;
}
.section-subtitle {
    color: #71889a;
    font-size: 20px;
    margin-bottom: 20px;
}

/* ============================================================
   CARDS
   ============================================================ */
.info-card {
    background: rgba(255,255,255,0.96);
    border: 1px solid #d7eaf1;
    border-radius: 18px;
    padding: 22px;
    min-height: 175px;
    box-shadow:
        0 8px 25px rgba(9,67,98,0.065);
    transition: 0.2s;
}
.info-card:hover {
    transform: translateY(-2px);
    border-color: #45cfe8;
    box-shadow:
        0 12px 32px rgba(0,165,200,0.13);
}
.endpoint-icon {
    font-size: 42px;
    margin-bottom: 10px;
}
.card-title {
    font-size: 24px;
    font-weight: 800;
    margin-bottom: 8px;
}
.card-text {
    text-align: justify;
    font-size: 18px;
    font-weight: 600;
    line-height: 1.5;
}

/* ============================================================
   Endpoint Accents
   ============================================================ */
.cyto-card {
    border-top: 5px solid #e84976;
}
.hemo-card {
    border-top: 5px solid #00a99d;
}
.death-card {
    border-top: 5px solid #7954e8;
}

/* ============================================================
   PREDICTION WORKSPACE
   ============================================================ */
.workspace {
    background: white;
    border: 1px solid #d4e8f0;
    border-radius: 21px;
    padding: 27px;
    box-shadow:
        0 10px 30px rgba(7,62,91,0.07);
    margin-top: 25px;
}

/* ============================================================
   MAIN MODE SELECTOR
   ============================================================ */
div[data-testid="stRadio"] > div {
    gap: 14px;
    width: 100%;
}

div[data-testid="stRadio"] label {
    font-size: 17px !important;
    font-weight: 700 !important;
}
.mode-description {
    background: #f0faff;
    border: 1px solid #cdebf4;
    border-radius: 12px;
    padding: 12px 16px;
    color: #587284;
    font-size: 16px;
    margin-bottom: 20px;
}

/* ============================================================
   BUTTONS
   ============================================================ */
div.stButton > button {
    border-radius: 11px;
    border: 1px solid #079fbd;
    background:
        linear-gradient(
            100deg,
            #056ac8,
            #00a9c7
        );
    color: white;
    font-weight: 750;
    min-height: 45px;
    transition: 0.2s;
}
div.stButton > button:hover {
    border-color: #00d5ed;
    box-shadow:
        0 7px 20px rgba(0,165,210,0.25);
    transform: translateY(-1px);
}
/* ============================================================
   DOWNLOAD BUTTONS
   ============================================================ */

div.stDownloadButton > button {
    border-radius: 11px !important;
    border: 1px solid #079fbd !important;
    background: linear-gradient(
        100deg,
        #056ac8,
        #00a9c7
    ) !important;
    color: white !important;
    font-weight: 750 !important;
    min-height: 45px !important;
    transition: 0.2s !important;
}

div.stDownloadButton > button:hover {
    border-color: #00d5ed !important;
    box-shadow: 0 7px 20px rgba(0,165,210,0.25) !important;
    transform: translateY(-1px) !important;
    color: white !important;
}

div.stDownloadButton > button:focus {
    background: linear-gradient(
        100deg,
        #056ac8,
        #00a9c7
    ) !important;
    color: white !important;
    border-color: #079fbd !important;
}

/* ============================================================
   TEXT AREA
   ============================================================ */
textarea {
    border-radius: 13px !important;
    border: 1px solid #cfe4ed !important;
}
textarea:focus {
    border-color: #00aaca !important;
    box-shadow:
        0 0 0 2px rgba(0,180,220,0.10) !important;
}

/* ============================================================
   RESULT CARDS
   ============================================================ */
.result-card {
    border-radius: 17px;
    padding: 21px;
    background: white;
    min-height: 150px;
    border: 1px solid #d9e9ef;
    box-shadow:
        0 7px 22px rgba(0,50,80,0.07);
}
.result-heading {
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 1.1px;
    color: #6b8190;
}
.result-value {
    font-size: 22px;
    font-weight: 800;
    margin-top: 10px;
}
.safe {
    color: #008f76;
}
.unsafe {
    color: #d93662;
}
.warning {
    color: #d18b00;
}
/* Hide Streamlit heading anchor icons throughout the app */
.stMarkdown h1 a,
.stMarkdown h2 a,
.stMarkdown h3 a,
.stMarkdown h4 a,
.stMarkdown h5 a,
.stMarkdown h6 a,
.stMarkdown [data-testid="stHeaderActionElements"] {
    display: none !important;
}
/* ============================================================
   STATUS
   ============================================================ */
.status-box {
    border-radius: 17px;
    padding: 19px 23px;
    background:
        linear-gradient(
            100deg,
            #e9fbff,
            #f5fdff
        );
    border-left: 6px solid #00aeca;
    margin: 20px 0;
}
.status-title {
    font-size: 18px;
    font-weight: 800;
    color: #07345f;
}
.status-text {
    color: #587284;
    margin-top: 5px;
    font-size: 13px;
    line-height: 1.6;
}

/* ============================================================
   FEATURE STRIP
   ============================================================ */
.feature-strip {
    display: flex;
    justify-content: space-between;
    align-items: stretch;
    gap: 18px;
    margin-top: 28px;
    padding: 20px 10px;
}
.feature-item {
    flex: 1;
    text-align: center;
    font-size: 17px;
    font-weight: 500;
    line-height: 1.5;
    padding: 18px 12px;
}
.feature-item:first-line {
    font-size: 32px;
}
.feature-item strong {
    font-size: 19px;
    font-weight: 800;
    color: #062b55;
}
/* ============================================================
   METRICS
   ============================================================ */
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #d8ebf2;
    border-radius: 15px;
    padding: 15px;
    box-shadow: 0 6px 20px rgba(7,62,91,0.045);
}

/* ============================================================
   DATAFRAME
   ============================================================ */
div[data-testid="stDataFrame"] {
    border-radius: 12px;
}

/* ============================================================
   Quick likks
   ============================================================ */
.sidebar-section-title {
    font-size: 16px;
    font-weight: 800;
    color: #062b55;
    letter-spacing: 0.8px;
    margin: 8px 0 12px 4px;
    padding-bottom: 8px;
}
/* ============================================================
   DIVIDER
   ============================================================ */
hr {
    border-color: #dcecf2;
}
/* Remove divider inside sidebar */
section[data-testid="stSidebar"] hr {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)


# PAGE CONFIGURATION
st.set_page_config(
    page_title="BPSPred | Bioactive Peptide Safety Predictor",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# SIDEBAR
with st.sidebar:

    # SIDEBAR LOGO
    st.markdown(
        '<div class="sidebar-logo">',
        unsafe_allow_html=True
    )

    st.image(
        img1,
        width=250
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    # NAVIGATION
    st.sidebar.markdown(
    """
    <div class="sidebar-section-title">
        Quick Links
    </div>
    """,
    unsafe_allow_html=True
    )
    
    page = st.radio(
        "Navigation",
        [
            "🏠  Home",
            "🧠  About Models",
            "📊  Datasets",
            "📖  User Manual",
            "📧  Contact Us"
        ],
        label_visibility="collapsed"
    )

    # SIDEBAR BANNER
    st.markdown(
        '<div class="sidebar-banner">',
        unsafe_allow_html=True
    )

    st.image(
        img2,
        use_container_width=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    #version and update
    st.markdown(
    '<div style="text-align: center; '
    'margin-top: 8px; '
    'font-size: 16px; '
    'color: #777; '
    'font-weight: 700;">'
    'Version_2.0<br>'
    '<span style="font-size:13px; font-weight:500;">'
    'Updated on 22.12.2026'
    '</span>'
    '</div>',
    unsafe_allow_html=True
    )
   
# HOME
if page == "🏠  Home":
    # WELCOME TITLE
    LIKE_API_URL = "https://script.google.com/macros/s/AKfycby4gZevNu6EJuWFvMdtpC996QOZVCV_vegVGRt1L5tq7LYpRWcgWtRJzJUTlH_wpxCa/exec"

    if "bpspred_liked" not in st.session_state:
        st.session_state.bpspred_liked = False

    try:
        response = requests.get(LIKE_API_URL, timeout=10)
        response.raise_for_status()
        total_likes = response.json().get("likes", 0)
    except Exception:
        total_likes = 0

    title_col, like_col = st.columns([9, 1])

    with title_col:
        st.markdown(
            """
            <div class="home-title">
                Welcome to <span class="bps">BPS</span><span class="pred">Pred</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    with like_col:
        st.markdown(
            """
            <style>
            div.st-key-bpspred_like_button button {
                background: transparent !important;
                color: #222222 !important;
                border: none !important;
                box-shadow: none !important;
                padding: 0px 4px !important;
                min-height: 0px !important;
                font-size: 14px !important;
                font-weight: 600 !important;
            }

            div.st-key-bpspred_like_button button:hover {
                background: transparent !important;
                color: #222222 !important;
                border: none !important;
                box-shadow: none !important;
            }

            div.st-key-bpspred_like_button button:focus {
                outline: none !important;
                box-shadow: none !important;
            }

            div.st-key-bpspred_like_button button:disabled {
                opacity: 1 !important;
                color: #222222 !important;
            }
            </style>
            """,
            unsafe_allow_html=True
        )

        if st.button(
            "❤️  LIKE US",
            key="bpspred_like_button",
            type="tertiary",
            disabled=st.session_state.bpspred_liked
        ):
            try:
                result = requests.post(LIKE_API_URL, timeout=15)
                result.raise_for_status()

                if result.json().get("success"):
                    st.session_state.bpspred_liked = True
                    st.toast("Thank you for supporting BPSPred! ❤️")
                    st.rerun()

            except Exception:
                st.warning("Unable to register your Like.")

    # HOME SUBTITLE
    st.markdown(
        """
        <div class="home-subtitle">
            BPSPred is a multi-endpoint prediction platform designed to provide comprehensive safety assessment
            of bioactive peptides. By integrating cheminformatics and bioinformatics approaches, it supports the systematic evaluation,
            early-stage screening, and prioritisation of safer peptide candidates for diverse applications.
        </div>
        """,
        unsafe_allow_html=True
    )

    # MODULE 1 DIVIDER
    st.markdown("""
    <div style="
        display:flex;
        align-items:center;
        gap:15px;
        margin:45px 0 25px 0;
    ">
        <div style="flex:1; height:1px; background:#CBD5E1;"></div>
        <span style="
            color:#2563EB;
            font-size:15px;
            font-weight:700;
            letter-spacing:3px;
            white-space:nowrap;
        ">MODULE 1.0</span>
        <div style="flex:1; height:1px; background:#CBD5E1;"></div>
    </div>
    """, unsafe_allow_html=True)

    # ENDPOINT CARDS
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            """
            <div class="info-card cyto-card">

            <div class="endpoint-icon">
                    🧬
            </div>

            <div class="card-title">
                    Cytotoxicity
            </div>

            <div class="card-text">
                    Predict cytotoxiity toward cells
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            """
            <div class="info-card hemo-card">

            <div class="endpoint-icon">
                    🩸
            </div>

            <div class="card-title">
                    Hemolysis
            </div>

            <div class="card-text">
                    Predict red blood cell lysis potential
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            """
            <div class="info-card death-card">

            <div class="endpoint-icon">
                    🧫
            </div>

            <div class="card-title">
                    Cell-death
            </div>

            <div class="card-text">
                    Predict cell-death induction potential
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    #Prediction workspace
    st.space("small")
    st.markdown(
        """
        <div class="section-subtitle">
            Choose a prediction mode and submit your peptide sequences.
        </div>
        """,
        unsafe_allow_html=True
    )

    # PREDICTION MODE
    prediction_mode = st.radio(
        "Prediction mode",
        [
            "🧬  Single Peptide Prediction",
            "📑  Batch Prediction"
        ],
        horizontal=True,
        label_visibility="collapsed"
    )

    # SINGLE PEPTIDE PREDICTION
    if prediction_mode == "🧬  Single Peptide Prediction":

        st.markdown(
            """
            <div class="mode-description">
                Enter only single peptide sequence using 20 standard
                one-letter natural amino acid codes only.
            </div>
            """,
            unsafe_allow_html=True
        )
        def reset_sequence():
            st.session_state["sequence_input"] = ""

        sequence = st.text_area(
            "Peptide sequence",
            placeholder="Example: KLLKLLLKLLK",
            height=80,
            label_visibility="collapsed",
            key="sequence_input"
        )

        # SEQUENCE VALIDATION
        clean_sequence = ""
        if sequence:
            clean_sequence = sequence
            valid_aa = set(
                "ACDEFGHIKLMNPQRSTVWY"
            )
            invalid = [
                aa
                for aa in clean_sequence
                if aa not in valid_aa
            ]
            if invalid:
                st.error(
                    "Invalid Sequence"

                )
            elif len(clean_sequence) < 2:
                st.error(
                    "Single amino acid is not accepted"
                )
            else:
                st.success(
                    f"Sequence accepted  •  "
                    f"Length: {len(clean_sequence)} residues"
                )

        # BUTTONS
        col_a, col_b = st.columns([3, 1])

        with col_a:
            predict = st.button(
                "▶  Predict Safety Profile",
                use_container_width=True,
                key="single_predict"
            )

        with col_b:
            reset = st.button(
                "↻  Reset",
                use_container_width=True,
                key="single_reset",
                on_click=reset_sequence
            )

        # DEMONSTRATION RESULT
        if predict and clean_sequence:

            valid_aa = set(
                "ACDEFGHIKLMNPQRSTVWY"
            )

            if all(
                aa in valid_aa
                for aa in clean_sequence
            ):
                ecfp_te = ecfp4_calculator([sequence])
                #cyt
                cyt_df = descriptor_calculator([clean_sequence], type="cyt")
                print(cyt_df.columns)
                print(cyt_d.iloc[:,:-1].columns)
                __, cyt_std_test = standerdization(cyt_d.iloc[:,:-1], cyt_df)
                pred_cyt = cytm.predict(cyt_std_test)

                if pred_cyt[0] == 0:
                    cyt_status = "Less Cytotoxic"
                    cyt_class = "safe"
                else:
                    cyt_status = "More Cytotoxic"
                    cyt_class = "unsafe"

                ad_stat_cyt= ad_analysis(ecfp_cyt, ecfp_te)

                #hem
                hem_df = descriptor_calculator([clean_sequence], type="hem")
                __, hem_std_test = standerdization(hem_d.iloc[:,:-1], hem_df)
                pred_hem = hemm.predict(hem_std_test)

                if pred_hem[0] == 0:
                    hem_status = "Less Hemolytic"
                    hem_class = "safe"
                else:
                    hem_status = "More Hemolytic"
                    hem_class = "unsafe"

                ad_stat_hem= ad_analysis(ecfp_hem, ecfp_te)

                #cdh
                cdh_df = descriptor_calculator([clean_sequence], type="cdh")
                __, cdh_std_test = standerdization(cd_d.iloc[:,:-1], cdh_df)
                pred_cdh = cdm.predict(cdh_std_test)

                if pred_cdh[0] == 0:
                    cdh_status = "Less Cell-death Initiating"
                    cdh_class = "safe"
                else:
                    cdh_status = "More Cell-death Initiating"
                    cdh_class = "unsafe"

                ad_stat_cdh= ad_analysis(ecfp_cd, ecfp_te)

                # SAFETY PROFILE HEADER
                st.markdown(
                    """
                    <div class="status-box">

                    <div class="status-title">
                        🛡️ BPSPred Safety Profile
                    </div>

                    <div class="status-text">
                        Prediction generated for the submitted
                        peptide sequence.
                    </div>

                    </div>
                    """,
                    unsafe_allow_html=True
                )

                # RESULT CARDS
                r1, r2, r3 = st.columns(3)

                with r1:

                    st.markdown(f"""
                        <div class="result-card">
                        <div class="result-heading">
                        CYTOTOXICITY
                        </div>
                        <div class="result-value {cyt_class}">
                        {cyt_status}
                        </div>
                        <div style="
                        color:#728997;
                        font-size:12px;
                        margin-top:8px;
                        ">AD Status: 
                        {ad_stat_cyt.iloc[0]}
                        </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with r2:
                    st.markdown(f"""
                        <div class="result-card">
                        <div class="result-heading">
                        HEMOLYSIS
                        </div>
                        <div class="result-value {hem_class}">
                        {hem_status}
                        </div>
                        <div style="
                        color:#728997;
                        font-size:12px;
                        margin-top:8px;
                        ">AD Status: 
                        {ad_stat_hem.iloc[0]}
                        </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with r3:
                    st.markdown(f"""
                        <div class="result-card">
                        <div class="result-heading">
                        CELL-DEATH
                        </div>
                        <div class="result-value {cdh_class}">
                        {cdh_status}
                        </div>
                        <div style="
                        color:#728997;
                        font-size:12px;
                        margin-top:8px;
                        "> AD Status: 
                        {ad_stat_cdh.iloc[0]}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

    # BATCH PREDICTION
    else:
        col_notification, col_download = st.columns([4, 1])
        with col_notification:
            st.markdown(
                """
                <div class="mode-description">
                    Upload an Excel file containing a
                    <b>Sequence</b> column to predict multiple
                    peptides simultaneously.
                </div>
                """,
                unsafe_allow_html=True
            )

        with col_download:
            sample_excel = pd.DataFrame({
                "Sequence": [
                    "SLFRSPYEK",
                    "IQAIPTYETMMTFFK",
                    "FPHIIVDVRQLEPVL"
                ]
            })
            excel_buffer = BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                sample_excel.to_excel(
                    writer,
                    index=False,
                    sheet_name="Sequences"
                )

            st.download_button(
                "📥 Sample Excel",
                data=excel_buffer.getvalue(),
                file_name="BPSPred_Module1_Sample_Input.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="module1_sample_excel_download",
                use_container_width=True,
                type="secondary"
            )

        uploaded_file = st.file_uploader(
            "Upload Excel dataset below",
            type=["xlsx"],
            help="The Excel file must contain a column named Sequence.",
            key="batch_upload"
        )

        if uploaded_file: 
            try:
                df = pd.read_excel(
                    uploaded_file
                )

                if "Sequence" not in df.columns:

                    st.error(
                        "The uploaded Excel file must contain "
                        "a column named 'Sequence'."
                    )
                else:
                    st.success(
                        f"Dataset loaded successfully  •  "
                        f"{len(df)} peptide(s) detected"
                    )

                    st.markdown(
                        '<div class="section-subtitle">'
                        'Preview of uploaded dataset'
                        '</div>',
                        unsafe_allow_html=True
                    )

                    st.dataframe(
                        df.head(10),
                        use_container_width=True,
                        hide_index=True
                    )

                    run_batch = st.button(
                        "▶  Run Batch Prediction",
                        use_container_width=True,
                        key="run_batch"
                    )

                    if run_batch:

                        result_df = df.copy()
                        sequences = df["Sequence"].tolist()

                        results = []
                        for sequence in sequences:

                            clean_sequence = sequence.strip()
                            ecfp_te = ecfp4_calculator([clean_sequence])

                            cyt_df = descriptor_calculator([clean_sequence], type="cyt")
                            _, cyt_std_test = standerdization(
                                cyt_d.iloc[:, :-1],
                                cyt_df
                            )

                            pred_cyt = cytm.predict(cyt_std_test)

                            if pred_cyt[0] == 0:
                                cyt_status = "Less Cytotoxic"
                            else:
                                cyt_status = "More Cytotoxic"

                            ad_stat_cyt = ad_analysis(ecfp_cyt, ecfp_te)

                            hem_df = descriptor_calculator([clean_sequence], type="hem")
                            _, hem_std_test = standerdization(
                                hem_d.iloc[:, :-1],
                                hem_df
                            )

                            pred_hem = hemm.predict(hem_std_test)

                            if pred_hem[0] == 0:
                                hem_status = "Less Hemolytic"
                            else:
                                hem_status = "More Hemolytic"

                            ad_stat_hem = ad_analysis(ecfp_hem, ecfp_te)

                            cdh_df = descriptor_calculator([clean_sequence], type="cdh")
                            _, cdh_std_test = standerdization(
                                cd_d.iloc[:, :-1],
                                cdh_df
                            )

                            pred_cdh = cdm.predict(cdh_std_test)

                            if pred_cdh[0] == 0:
                                cdh_status = "Less Cell-death Initiating"
                            else:
                                cdh_status = "More Cell-death Initiating"

                            ad_stat_cdh = ad_analysis(ecfp_cd, ecfp_te)


                            results.append({
                                "Sequence": clean_sequence,

                                "Cytotoxicity": cyt_status,
                                "Cytotoxicity_AD": ad_stat_cyt.values[0],

                                "Hemolytic": hem_status,
                                "Hemolytic_AD": ad_stat_hem.values[0],

                                "Cell-death": cdh_status,
                                "Cell-death_AD": ad_stat_cdh.values[0]
                            })

                        batch_result_df = pd.DataFrame(results)


                        # Batch prediction
                        result_df = batch_result_df

                        st.success(
                            "Batch prediction completed successfully."
                        )

                        st.dataframe(
                            result_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        csv_data = result_df.to_csv(
                            index=False
                        )

                        st.download_button(
                            "⬇️ Download Prediction Results",
                            data=csv_data,
                            file_name="BPSPred_results.csv",
                            mime="text/csv",
                            use_container_width=True,
                            key="download_results"
                        )
                           
            except Exception as e:
                st.error(
                    f"Unable to read the uploaded Excel file: {e}"
                )
                
# ABOUT THE MODEL
elif page == "🧠  About Models":

    st.markdown(
        """
        <div class="home-title">
            About the <span> Models</span>
        </div>

        <div class="home-subtitle">
            Machine learning-assisted multi-endpoint framework
            for bioactive peptide safety assessment.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="info-card cyto-card">


            <div class="card-title">
                Cytotoxicity Model
            </div>

            <div class="card-text">
                <p>
                The BPSPred cytotoxic model was developed using curated peptide datasets collected from multiple
                established databases, including DBAASP v3 and DCTpep, obtaining 236 peptides, comprising 152 cytotoxic 
                and 84 non-cytotoxic peptides. Peptides with a 50% cytotoxicity concentration of ≤100 μM were classified 
                as more cytotoxic, while those above 100 μM were considered less cytotoxic. 
                </p>
                <hr>
                <p>
                The model development incorporated combined molecular representations, including AAIindices, Mordred, and integrated 
                peptide descriptors with an accuracy of 89%.
                </p>
                <hr>
                <p>
                The best-performing model was selected based on MCC robustness, providing a reliable computational
                approach for assessing the cytotoxic potential of bioactive peptides.
                </p>
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            """
            <div class="info-card hemo-card">

            <div class="card-title">
                Hemolysis Model
            </div>

            <div class="card-text">
                <p>
                The BPSPred hemolysis model was developed using curated peptide datasets collected from multiple established databases, 
                including DBAASP v3 and Hemolytik 2.0, obtaining 2,384 peptides, comprising 1,088 hemolytic and 1,296 
                non-hemolytic peptides. Peptides with a 50% hemolysis concentration of ≤100 μM were classified as more hemolytic, 
                while those above 100 μM were considered less hemolytic.
                </p>
                <hr>
                <p>
                The model development incorporated combined molecular representations, including AAIndices, Mordred, and integrated 
                peptide descriptors with an accuracy of 85%.
                </p>
                <hr>
                <p>
                The best-performing model was selected based on MCC robustness, providing a reliable computational 
                approach for assessing the hemolytic potential of bioactive peptides.
                </p>
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            """
            <div class="info-card death-card">


            <div class="card-title">
                Cell-death Model
            </div>

            <div class="card-text">
                <p>
                The BPSPred cell-death model was developed using peptides collected from curated DBAASP v3 and DCTpep databases, 
                obtaining 344 peptides, comprising 198 more cell-death initiating
                and 146 less cell-death initating peptides. Peptides with a 50% cell-death concentration of ≤100 μM were classified 
                as more cell-death initating, while above 100 μM were considered less cell-death initiating.
                </p>
                <hr>
                <p>
                The model development incorporated combined molecular representations, including AAIndices, RDKit, 
                and integrated peptide descriptors with an accuracy of 84%.
                </p>
                <hr>
                <p>
                The best-performing model was selected based on MCC robustness, 
                providing a reliable computational approach for assessing the cell-death potential of bioactive peptides.
                </p>
            </div>

            </div>
            """,
            unsafe_allow_html=True
        )
    
    # PROINFLAMMATORY I MODEL
    st.markdown("""
    <style>
    .bps-proinf-card {
        width: 100%;
        box-sizing: border-box;
        padding: 24px 28px;
        margin: 22px 0;
        background: #FFFFFF !important;
        border: 1px solid #DCE3EB;
        border-left: 6px solid #2563EB;
        border-radius: 16px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.07);
        transition: transform 0.3s ease,
                    box-shadow 0.3s ease,
                    border-color 0.3s ease;
    }

    .bps-proinf-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 26px rgba(37, 99, 235, 0.16);
        border-color: #60A5FA;
    }

    .bps-proinf-card h3 a,
    .bps-proinf-card h3 a:hover,
    .bps-proinf-card h3 a:focus,
    .bps-proinf-card h3 [data-testid="stHeaderActionElements"] {
        display: none !important;
    }
    .bps-proinf-card p {
    font-size: 20px !important;
    line-height: 1.5 !important;
    color: #334155 !important;
    text-align: justify !important;
    text-justify: inter-word;
    }
    </style>

    <div class="bps-proinf-card">

    <h3 style="
        color:#1D4ED8 !important;
        font-size:23px !important;
        font-weight:800 !important;
        margin:0 0 14px 0 !important;
    ">
    Proinflammatory Risk Model
    </h3>

    <p style="color:#334155 !important;font-size:22px !important;line-height:2 !important; font-weight:400 !important;">
    The BPSPred proinflammatory risk assesment model was developed
    using a curated peptide dataset and a hybrid computational
    framework integrating machine learning and sequence similarity
    analysis. An XGBRFClassifier was employed to capture
    sequence-derived molecular patterns associated with
    proinflammatory potential.
    </p>

    <hr style="border:0;border-top:1px solid #E5EAF0;margin:16px 0;">

    <p style="color:#334155 !important;font-size:22px !important;line-height:2 !important; font-weight:400 !important;">
    The framework combines machine learning-based prediction
    (70%) with BLAST-based sequence similarity analysis (30%),
    integrating descriptor-based molecular information and
    sequence-level homology evidence to obtain a consensus
    prediction probability.
    </p>

    <hr style="border:0;border-top:1px solid #E5EAF0;margin:16px 0;">

    <p style="color:#334155 !important;font-size:22px !important;line-height:2 !important; font-weight:400 !important;">
    This hybrid approach provides an additional computational
    dimension for evaluating the potential proinflammatory risk of bioactive peptides within the integrated
    BPSPred safety assessment framework.
    </p>

    </div>
    """, unsafe_allow_html=True)

    # FEATURE STRIP
    st.markdown(
        """
        <div class="feature-strip">

        <div class="feature-item">
            🧬<br>
            <strong>Multi-Endpoint</strong><br>
            Four safety endpoints
        </div>

        <div class="feature-item">
            🧠<br>
            <strong>Machine Learning</strong><br>
            Data-driven prediction
        </div>

        <div class="feature-item">
            ⚡<br>
            <strong>BLAST</strong><br>
            Sequence similarity covered
        </div>

        <div class="feature-item">
            📑<br>
            <strong>Batch Analysis</strong><br>
            Manual, Excel, and FASTA inputs
        </div>

        <div class="feature-item">
            🛡️<br>
            <strong>Safety Profiling</strong><br>
            Integrated assessment
        </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# Datasets
elif page == "📊  Datasets":

    st.markdown(
        """
        <div class="home-title">
            Training and <span>Test Sets</span>
        </div>

        <div class="home-subtitle">
            Datasets used for model training
            and independent validation of the BPSPred
            safety endpoints.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # CYTOTOXICITY
    st.markdown("### 50% Cytotoxicity")

    c1, c2 = st.columns(2)

    with c1:
        if st.button(
            "👁 View Training Dataset",
            key="view_train_cyto",
            use_container_width=True
        ):

            st.dataframe(
                tr_cyto,
                use_container_width=True,
                height=400
            )

    with c2:
        csv_train_cyto = tr_cyto.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Training Dataset",
            data=csv_train_cyto,
            file_name="cytotoxicity_training_dataset.csv",
            mime="text/csv",
            key="download_train_cyto",
            use_container_width=True
        )

    c3, c4 = st.columns(2)

    with c3:
        if st.button(
            "👁 View Test Dataset",
            key="view_test_cyto",
            use_container_width=True
        ):

            st.dataframe(
                te_cyto,
                use_container_width=True,
                height=400
            )

    with c4:
        csv_test_cyto = te_cyto.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Test Dataset",
            data=csv_test_cyto,
            file_name="cytotoxicity_test_dataset.csv",
            mime="text/csv",
            key="download_test_cyto",
            use_container_width=True
        )

    st.divider()

    # HEMOLYSIS
    st.markdown("### 50% Hemolysis")

    c5, c6 = st.columns(2)

    with c5:

        if st.button(
            "👁 View Training Dataset",
            key="view_train_hemo",
            use_container_width=True
        ):

            st.dataframe(
                tr_hemo,
                use_container_width=True,
                height=400
            )

    with c6:
        csv_train_hemo = tr_hemo.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Training Dataset",
            data=csv_train_hemo,
            file_name="hemolytic_training_dataset.csv",
            mime="text/csv",
            key="download_train_hemo",
            use_container_width=True
        )

    c7, c8 = st.columns(2)

    with c7:

        if st.button(
            "👁 View Test Dataset",
            key="view_test_hemo",
            use_container_width=True
        ):

            st.dataframe(
                te_hemo,
                use_container_width=True,
                height=400
            )

    with c8:
        csv_test_hemo = te_hemo.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Test Dataset",
            data=csv_test_hemo,
            file_name="hemolytic_test_dataset.csv",
            mime="text/csv",
            key="download_test_hemo",
            use_container_width=True
        )

    st.divider()

        # CELL-DEATH
    st.markdown("### 50% Cell-death")

    c9, c10 = st.columns(2)

    with c9:
        if st.button(
            "👁 View Training Dataset",
            key="view_train_cell",
            use_container_width=True
        ):

            st.dataframe(
                tr_cell,
                use_container_width=True,
                height=400
            )

    with c10:

        csv_train_cell = tr_cell.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Training Dataset",
            data=csv_train_cell,
            file_name="cell_death_training_dataset.csv",
            mime="text/csv",
            key="download_train_cell",
            use_container_width=True
        )

    c11, c12 = st.columns(2)
    with c11:

        if st.button(
            "👁 View Test Dataset",
            key="view_test_cell",
            use_container_width=True
        ):

            st.dataframe(
                te_cell,
                use_container_width=True,
                height=400
            )

    with c12:
        csv_test_cell = te_cell.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "📥 Download Test Dataset",
            data=csv_test_cell,
            file_name="cell_death_test_dataset.csv",
            mime="text/csv",
            key="download_test_cell",
            use_container_width=True
        )

    st.divider()

    # PROINFLAMMATORY RISK
    st.markdown("### Proinflammatory Risk")

    c13, c14 = st.columns(2)

    with c13:
        if st.button(
            "👁 View Training Dataset",
            key="view_train_proinf",
            use_container_width=True
        ):
            st.dataframe(proinf_tr, use_container_width=True, height=400)

    with c14:
        csv_train_proinf = proinf_tr.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Training Dataset",
            data=csv_train_proinf,
            file_name="proinflammatory_risk_training_dataset.csv",
            mime="text/csv",
            key="download_train_proinf",
            use_container_width=True
        )

    c15, c16 = st.columns(2)

    with c15:
        if st.button(
            "👁 View Validation Dataset",
            key="view_val_proinf",
            use_container_width=True
        ):
            st.dataframe(proinf_val, use_container_width=True, height=400)

    with c16:
        csv_val_proinf = proinf_val.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Validation Dataset",
            data=csv_val_proinf,
            file_name="proinflammatory_risk_validation_dataset.csv",
            mime="text/csv",
            key="download_val_proinf",
            use_container_width=True
        )

    c17, c18 = st.columns(2)

    with c17:
        if st.button(
            "👁 View Test Dataset",
            key="view_test_proinf",
            use_container_width=True
        ):
            st.dataframe(proinf_te, use_container_width=True, height=400)

    with c18:
        csv_test_proinf = proinf_te.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Test Dataset",
            data=csv_test_proinf,
            file_name="proinflammatory_risk_test_dataset.csv",
            mime="text/csv",
            key="download_test_proinf",
            use_container_width=True
        )

    st.divider()

# User Manual
elif page == "📖  User Manual":

    st.markdown(
        """
        <div class="home-title">
            User <span>Manual</span>
        </div>

        <div class="home-subtitle">
            Guidelines for using BPSPred for multi-endpoint
            safety assessment of bioactive peptides.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <h3 style="color:#0F4C81;">1. Single Peptide Prediction</h3>

    <p>
    <strong>MODULE 1:</strong> Navigate to the prediction section and select
    <strong>Single Peptide Prediction</strong>. Enter a valid peptide
    sequence using the standard single-letter amino acid codes
    (<strong>A–Z</strong> with the 20 standard amino acids) in the
    input box. After entering the sequence, click the
    <strong>Predict Safety Profile</strong> button to initiate the analysis.
    BPSPred evaluates the submitted peptide using three independent
    safety endpoints: <strong>Cytotoxicity</strong>,
    <strong>Hemolytic Activity</strong>, and
    <strong>Cell-death</strong>. The corresponding predicted safety
    status and Applicability Domain (AD) information are displayed
    for each endpoint.
    </p>

    <hr>

    <h3 style="color:#0F4C81;">2. Batch Prediction</h3>

    <p>
    <strong>MODULE 1:</strong> To analyze multiple peptide sequences simultaneously, select
    <strong>Batch Prediction</strong> and upload an
    <strong>Excel (.xlsx) file</strong> containing the <strong>Sequence</strong> column
    in the required input format.
    After uploading the file, click <strong>Predict Safety Profile</strong> to
    process all submitted peptide sequences. The prediction results
    for the three safety endpoints are displayed in a tabular format.
    The resulting dataset can also be <strong>downloaded</strong>
    for further analysis and documentation.
    <br><br>
    <strong>MODULE 2:</strong> This module enables the assessment of potential proinflammatory
    cytokinins (IL-1alpha, IL-1beta, TNF-alpha, IL-6, IL-8, IK-12, IL-17, IL-18, and IL-23) using the integrated hybrid prediction framework.
    Submit peptide sequences in the supported input (Manual input, Excel file, or Fasta format) format to obtain
    the corresponding prediction results.
    </p>

    <hr>

    <h3 style="color:#0F4C81;">3. Interpreting the Results</h3>

    <p>
    <strong>MODULE 1:</strong> BPSPred provides predictions for three important safety-related
    endpoints of bioactive peptides.
    The <strong>Cytotoxicity Status</strong> indicates whether the
    peptide is predicted to be <strong>50% Cytotoxic</strong> or
    <strong> Less cytotoxic</strong>.
    The <strong>Hemolysis Status</strong> indicates whether the
    peptide is predicted to exhibit <strong>50% Hemolytic</strong> or
    <strong>Less hemolytic</strong> activity.
    The <strong>Cell-death Status</strong> indicates whether the
    peptide is predicted to have <strong> 50% Cell-death inducing</strong>
    or <strong>Less cell-eath inducing</strong> activity. The <strong>Applicability Domain (AD) Status</strong> indicates
    whether the query peptide falls within the chemical and
    structural space represented by the peptides used
    for model development. Predictions within the AD are considered
    more reliable, whereas <strong>Outside AD</strong> predictions
    should be interpreted with caution. The predictions generated by BPSPred are intended to support
    preliminary safety assessment and prioritization. Users should
    consider the model predictions together with experimental
    evidence, physicochemical properties, and other relevant
    biological information before drawing final conclusions.
    <br><br>
    <strong>MODULE 2:</strong> The <strong>Proinflammatory-indicing risk Status</strong> represents the final prediction generated by the hybrid 
    machine learning–BLAST model, integrating machine learning predictions with sequence-similarity information. If the query peptide exactly 
    matches a peptide in the training dataset, BPSPred reports its corresponding <strong>experimental value</strong> rather than generating a model-based 
    prediction. Otherwise, the hybrid model provides the predicted status. 
    These results are intended for preliminary screening and should be interpreted with appropriate caution.
    </p>

    <hr>

    <h3 style="color:#0F4C81;">4. Terms of Use</h3>

    <p>
    <strong>BPSPred</strong> has been developed by the
    <strong>DTC Laboratory</strong> and is intended
    <strong>solely for research and academic purposes</strong>.
    The predictions generated by this server should not be considered
    a substitute for experimental validation, clinical assessment,
    or regulatory evaluation.For technical issues, calculation-related
    problems, or further information regarding the server, please
    contact the individuals listed in the <strong>Contact Us</strong>
    section.
    </p>

    <hr>
    
    <h3 style="color:#0F4C81;">5. Cite Us</h3>

    <p>
    <strong>Reference</strong> will be available soon. Still then one can use the expert system
    acknowledging DTC Laboratory, Jadavpur University.
    </p>

    """, unsafe_allow_html=True)


# CONTACT US
elif page == "📧  Contact Us":

    from PIL import Image
    from io import BytesIO

    # Load photographs
    contact_images = joblib.load("input.joblib")

    contact_img1 = Image.open(
        BytesIO(contact_images["image1"])
    )
    contact_img2 = Image.open(
        BytesIO(contact_images["image2"])
    )
    contact_img3 = Image.open(
        BytesIO(contact_images["image3"])
    )

    st.markdown(
        """
        <div class="home-title">
            Contact <span>Us</span>
        </div>

        <div class="home-subtitle">
            For queries, technical assistance,
            or information regarding BPSPred Contact individuals.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # PRINCIPAL INVESTIGATOR
    st.markdown("""
    <h3 style="color:#0F4C81;">Principal Investigator</h3>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([4.5, 1.5])

    with col1:
        st.markdown("""
        <div style="line-height:1.7; margin-left:10px; margin-bottom:25px;">
        <span style="font-size:22px; font-weight:bold;">
        Prof. Kunal Roy
        </span><br>
        Drug Theoretics and Cheminformatics Laboratory<br>
        Department of Pharmaceutical Technology<br>
        Jadavpur University, Kolkata, India<br>
        <a href="mailto:kunal.roy@jadavpuruniversity.in">
        kunal.roy@jadavpuruniversity.in
        </a>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.image(contact_img1, width= 180)

    st.divider()

    # DEVELOPERS
    st.markdown("""
    <h3 style="color:#0F4C81;">Developed by</h3>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    # Developer 1
    with col1:

        text_col, image_col = st.columns([2.5, 1.5])

        with text_col:
            st.markdown("""
            <div style="line-height:1.7;">
            <span style="font-size:22px; font-weight:bold;">
            Somnath Ghosh
            </span><br>
            Drug Theoretics and Cheminformatics Laboratory<br>
            Department of Pharmaceutical Technology<br>
            Jadavpur University, Kolkata, India<br>
            <a href="mailto:gsomnath9734@gmail.com">
            gsomnath9734@gmail.com
            </a>
            </div>
            """, unsafe_allow_html=True)

        with image_col:
            st.image(
                contact_img2.resize((150, 165)),
                width=150
            )

    # Developer 2
    with col2:

        text_col, image_col = st.columns([2.5, 1.5])

        with text_col:
            st.markdown("""
            <div style="line-height:1.7;">
            <span style="font-size:22px; font-weight:bold;">
            Souvik Pore
            </span><br>
            Drug Theoretics and Cheminformatics Laboratory<br>
            Department of Pharmaceutical Technology<br>
            Jadavpur University, Kolkata, India<br>
            <a href="mailto:souvikpore123@gmail.com">
            souvikpore123@gmail.com
            </a>
            </div>
            """, unsafe_allow_html=True)

        with image_col:
            st.image(contact_img3, width=150)

# =========================================================================================================================================================================
                                                        #MODULE 2.0#
# ==========================================================================================================================================================================

if page == "🏠  Home":
    from html import escape
    from io import BytesIO

    # COMMON SETTINGS
    VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")

    BASE_DIR = Path(__file__).resolve().parent

    FASTA_FILE = BASE_DIR / "training_seq_mod2.fasta"
    CLASS_FILE = BASE_DIR / "subject_classmod2.joblib"
    BLAST_DB_DIR = BASE_DIR / "blast_db"

    BLAST_TASK = "blastp-short"
    BLAST_EVALUE = 0.01

    ML_WEIGHT = 0.70
    BLAST_WEIGHT = 0.30
    PREDICTION_THRESHOLD = 0.50


    # SEQUENCE VALIDATION
    def validate_peptides(peptide_list):
        valid_peptides = []
        for peptide in peptide_list:
            peptide = str(peptide).strip()
            if len(peptide) < 2:
                raise ValueError(
                    f"Invalid sequence '{peptide}': "
                    "at least 2 amino acid residues are required."
                )

            if peptide != peptide.upper():
                raise ValueError(
                    f"Invalid sequence '{peptide}': "
                    "lowercase letters are not accepted."
                )

            if not all(aa in VALID_AA for aa in peptide):
                raise ValueError(
                    f"Invalid sequence '{peptide}': "
                    "only the 20 standard amino acid codes are accepted."
                )
            valid_peptides.append(peptide)
        return valid_peptides

    # PREPARE BLAST DATABASE
    def prepare_blast_database():

        if not shutil.which("makeblastdb"):
            raise RuntimeError("makeblastdb is not installed.")

        if not shutil.which("blastp"):
            raise RuntimeError("blastp is not installed.")

        if not FASTA_FILE.exists():
            raise FileNotFoundError(
                "Training FASTA file not found."
            )

        BLAST_DB_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        db_prefix = BLAST_DB_DIR / "training_db"

        database_files = [
            Path(str(db_prefix) + ".pin"),
            Path(str(db_prefix) + ".phr"),
            Path(str(db_prefix) + ".psq")
        ]

        if not all(f.exists() for f in database_files):

            command = [
                "makeblastdb",
                "-in", str(FASTA_FILE),
                "-dbtype", "prot",
                "-out", str(db_prefix),
                "-parse_seqids"
            ]

            result = subprocess.run(
                command,
                capture_output=True,
                text=True
            )

            if result.returncode != 0:
                raise RuntimeError(
                    "BLAST database creation failed:\n"
                    + result.stderr
                )

        return str(db_prefix)

    # BLAST SEARCH
    def perform_blast(sequences, db_prefix, subject_class):

        results = []

        with tempfile.TemporaryDirectory() as temp_dir:

            query_file = os.path.join(
                temp_dir, "query.fasta"
            )

            output_file = os.path.join(
                temp_dir, "blast_results.txt"
            )

            # Write query FASTA
            with open(query_file, "w") as f:

                for i, sequence in enumerate(sequences):

                    f.write(f">Q_{i}\n{sequence}\n")

            command = [
                "blastp",
                "-task", BLAST_TASK,
                "-query", query_file,
                "-db", db_prefix,
                "-out", output_file,
                "-outfmt", "6 qseqid sseqid bitscore evalue",
                "-evalue", str(BLAST_EVALUE),
                "-max_target_seqs", "1000000",
                "-max_hsps", "1"
            ]

            result = subprocess.run(
                command,
                capture_output=True,
                text=True
            )

            if result.returncode != 0:
                raise RuntimeError(
                    "BLAST search failed:\n" + result.stderr
                )

            # Read BLAST results
            columns = [
                "qseqid", "sseqid", "bitscore", "evalue"
            ]

            if os.path.getsize(output_file) > 0:

                hits = pd.read_csv(
                    output_file,
                    sep="\t",
                    names=columns
                )

            else:

                hits = pd.DataFrame(columns=columns)

            # Calculate BLAST scores
            for i in range(len(sequences)):

                query_hits = hits[
                    hits["qseqid"] == f"Q_{i}"
                ]

                total_score = 0.0
                positive_score = 0.0
                hit_count = 0

                for _, hit in query_hits.iterrows():

                    subject_id = hit["sseqid"]

                    if subject_id not in subject_class:
                        continue

                    bitscore = float(hit["bitscore"])
                    label = int(subject_class[subject_id])

                    if bitscore <= 0:
                        continue

                    total_score += bitscore
                    positive_score += bitscore * label

                    hit_count += 1

                if hit_count > 0 and total_score > 0:

                    blast_score = (
                        positive_score / total_score
                    )

                    blast_hit = True

                else:

                    blast_score = None
                    blast_hit = False

                results.append({
                    "BLAST Score": blast_score,
                    "BLAST Hit": blast_hit,
                    "BLAST Hit Count": hit_count
                })

        return results

    # HYBRID PREDICTION
    def predict_modelmod2(valid_peptides):

        results = [None] * len(valid_peptides)

        # EXACT TRAINING SEQUENCE MATCHING
        training_sequence_class = dict(
            zip(
                proinf_tr.iloc[:, 0].astype(str).str.strip(),
                proinf_tr.iloc[:, 1]
            )
        )

        unmatched_peptides = []
        unmatched_indices = []

        for i, peptide in enumerate(valid_peptides):

            if peptide in training_sequence_class:

                actual_class = int(
                    training_sequence_class[peptide]
                )

                results[i] = {
                    "Sl. No.": i + 1,
                    "Peptide Sequence": peptide,
                    "ML Probability": None,
                    "BLAST Score": None,
                    "BLAST Hit": False,
                    "Prediction Probability": float(actual_class),
                    "Predicted Class": (
                        "Positive" if actual_class == 1
                        else "Negative"
                    ),
                    "Prediction Status": "Exact Training Match"
                }

            else:

                unmatched_peptides.append(peptide)
                unmatched_indices.append(i)

        # ML + BLAST FOR UNMATCHED SEQUENCES
        if unmatched_peptides:
            descriptor_df = calculate_all_descriptors(
                unmatched_peptides
            )
            X = descriptor_df[selected_features].copy()
            avg = training_descriptors[selected_features].mean()
            stdev = training_descriptors[
                selected_features
            ].std().replace(0, 1).fillna(1)
            X = X.apply(pd.to_numeric, errors="raise")
            X_scaled = (X - avg) / stdev
            X_scaled = X_scaled.replace(
                [np.inf, -np.inf], np.nan
            ).fillna(0)

            # ML PROBABILITY
            probabilities = modelmod2.predict_proba(
                X_scaled
            )

            positive_index = list(
                modelmod2.classes_
            ).index(1)

            ml_probabilities = probabilities[
                :, positive_index
            ]

            subject_class = joblib.load(CLASS_FILE)
            db_prefix = prepare_blast_database()
            blast_results = perform_blast(
                unmatched_peptides,
                db_prefix,
                subject_class
            )

            # FINAL HYBRID PROBABILITY
            for index, peptide, ml_prob, blast in zip(
                unmatched_indices,
                unmatched_peptides,
                ml_probabilities,
                blast_results
            ):

                ml_prob = float(ml_prob)

                blast_score = blast["BLAST Score"]
                blast_hit = blast["BLAST Hit"]

                # Hybrid probability
                if blast_hit:

                    final_probability = (
                        ML_WEIGHT * ml_prob
                        + BLAST_WEIGHT * blast_score
                    )

                else:

                    final_probability = ml_prob

                # Final classification
                predicted_class = (
                    "Positive"
                    if final_probability >= PREDICTION_THRESHOLD
                    else "Negative"
                )

                results[index] = {
                    "Sl. No.": index + 1,
                    "Peptide Sequence": peptide,
                    "ML Probability": ml_prob,
                    "BLAST Score": blast_score,
                    "BLAST Hit": blast_hit,
                    "Prediction Probability": float(
                        final_probability
                    ),
                    "Predicted Class": predicted_class,
                    "Prediction Status": (
                        "ML + BLAST"
                        if blast_hit
                        else "ML Only (No BLAST Hit)"
                    )
                }

        return results

    
    def display_prediction_results(results, filename):
        if not results:
            return
        result_df = pd.DataFrame(results)

        st.markdown("""
        <div style="margin:35px 0 18px 0;">
            <div style="
                font-size:26px;
                font-weight:800;
                color:#163B59;
            ">
                Prediction Results
            </div>
            <div style="
                font-size:14px;
                color:#71889A;
                margin-top:5px;
            ">
                Prediction summary for submitted peptide sequences
            </div>
        </div>
        """, unsafe_allow_html=True)

        rows_html = ""

        for row in results:

            safe_peptide = escape(str(row["Peptide Sequence"]))
            safe_class = escape(str(row["Predicted Class"]))

            # Class-specific styling
            if safe_class == "Positive":
                class_color = "#DC2626"
                class_bg = "#FEE2E2"
                class_border = "#FECACA"
                dot_color = "#DC2626"

            else:
                class_color = "#16A34A"
                class_bg = "#DCFCE7"
                class_border = "#BBF7D0"
                dot_color = "#16A34A"

            rows_html += f"""
            <tr>
                <td class="serial">{row['Sl. No.']:02d}</td>

                <td class="sequence">{safe_peptide}</td>

                <td class="probability">
                    <span class="probability-badge">
                        {row['Prediction Probability']:.4f}
                    </span>
                </td>

                <td class="prediction">
                    <span class="class-badge"
                        style="
                            color:{class_color};
                            background:{class_bg};
                            border:1px solid {class_border};
                        ">
                        <span class="status-dot"
                            style="background:{dot_color};">
                        </span>
                        {safe_class}
                    </span>
                </td>
            </tr>
            """

        table_html = f"""
        <style>

        .prediction-table-wrapper {{
            width:100%;
            overflow-x:auto;
            border:1px solid #DCE6EF;
            border-radius:16px;
            background:#FFFFFF;
            box-shadow:0 8px 25px rgba(20,55,85,0.08);
        }}

        .prediction-table {{
            width:100%;
            min-width:700px;
            border-collapse:collapse;
            font-family:Arial,sans-serif;
        }}

        .prediction-table thead {{
            background:linear-gradient(110deg,#102F4C,#175477);
            color:#FFFFFF;
        }}

        .prediction-table th {{
            padding:19px 16px;
            font-size:12px;
            font-weight:800;
            letter-spacing:0.8px;
            text-align:center;
            white-space:nowrap;
        }}

        .prediction-table th:nth-child(2) {{
            text-align:left;
        }}

        .prediction-table td {{
            padding:18px 16px;
            border-bottom:1px solid #E8EEF4;
            font-size:14px;
        }}

        .prediction-table tbody tr:nth-child(even) {{
            background:#F3F8FC;
        }}

        .prediction-table tbody tr:nth-child(odd) {{
            background:#FFFFFF;
        }}

        .prediction-table tbody tr:hover {{
            background:#EAF4FA;
        }}

        .prediction-table tbody tr:last-child td {{
            border-bottom:none;
        }}

        .serial {{
            text-align:center;
            font-weight:800;
            color:#71889A;
            width:80px;
        }}

        .sequence {{
            font-family:monospace;
            font-size:14px;
            font-weight:600;
            color:#243F55;
            overflow-wrap:anywhere;
            min-width:280px;
        }}

        .probability {{
            text-align:center;
        }}

        .probability-badge {{
            display:inline-block;
            padding:8px 16px;
            background:#EAF2FF;
            color:#2457A7;
            border:1px solid #D5E4FF;
            border-radius:30px;
            font-size:14px;
            font-weight:800;
            white-space:nowrap;
        }}

        .prediction {{
            text-align:center;
        }}

        .class-badge {{
            display:inline-flex;
            align-items:center;
            gap:8px;
            padding:8px 16px;
            border-radius:30px;
            font-size:13px;
            font-weight:800;
            white-space:nowrap;
        }}

        .status-dot {{
            width:7px;
            height:7px;
            border-radius:50%;
            display:inline-block;
        }}

        </style>

        <div class="prediction-table-wrapper">
            <table class="prediction-table">

                <thead>
                    <tr>
                        <th>SL. NO.</th>
                        <th>PEPTIDE SEQUENCE</th>
                        <th>PREDICTION PROBABILITY</th>
                        <th>PREDICTED CLASS</th>
                    </tr>
                </thead>

                <tbody>
                    {rows_html}
                </tbody>

            </table>
        </div>
        """

        st.html(table_html)

        # Excel output
        excel_buffer = BytesIO()

        result_df[
            [
                "Sl. No.",
                "Peptide Sequence",
                "Prediction Probability",
                "Predicted Class"
            ]
        ].to_excel(
            excel_buffer,
            index=False,
            engine="openpyxl"
        )

        st.download_button(
            label="📥 Download Prediction Results (Excel)",
            data=excel_buffer.getvalue(),
            file_name=filename.replace(".csv", ".xlsx"),
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"download_{filename}"
        )
        
    # Module 2.0 divider
    st.markdown("""
    <div style="
        display:flex;
        align-items:center;
        gap:15px;
        margin:45px 0 25px 0;
    ">
        <div style="flex:1;height:1px;background:#CBD5E1;"></div>
        <span style="
            color:#2563EB;
            font-size:15px;
            font-weight:700;
            letter-spacing:3px;
            white-space:nowrap;
        ">MODULE 2.0</span>
        <div style="flex:1;height:1px;background:#CBD5E1;"></div>
    </div>
    """, unsafe_allow_html=True)

    
    # PROINFLAMMATORY RISK CARD
    st.html("""
    <style>
    .risk-card {
        transition:all 0.25s ease;
    }

    .risk-card:hover {
        transform:translateY(-5px);
        box-shadow:0 14px 32px rgba(9,67,98,0.15);
        border-color:#E58A45;
    }
    </style>

    <div class="risk-card" style="
        width:100%;
        padding:22px;
        background:#FFFFFF;
        border:1px solid #D7EAF1;
        border-top:5px solid #E58A45;
        border-radius:18px;
        box-sizing:border-box;
        box-shadow:0 8px 25px rgba(9,67,98,0.065);
    ">
        <div style="font-size:48px;margin-bottom:10px;">🦠</div>

        <div style="
            font-size:24px;
            font-weight:800;
            margin-bottom:8px;
            color:#000000;
        ">
            Proinflammatory Risk
        </div>

        <div style="
            text-align:justify;
            font-size:18px;
            font-weight:600;
            line-height:1.5;
            color:#475569;
        ">
            Predict peptide-associated proinflammatory safety potential.
        </div>
    </div>
    """)

    # INPUT WORKSPACE
    st.space("small")
    st.markdown("""
    <div class="section-subtitle">
        Choose an input mode to submit your peptide sequences.
    </div>
    """, unsafe_allow_html=True)

    input_mode = st.radio(
        "Input mode",
        [
            "✍️  Manual",
            "📗  Excel",
            "📑  FASTA"
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="v2_input_mode"
    )

    # MANUAL INPUT
    if input_mode == "✍️  Manual":

        st.markdown("""
        <div class="mode-description">
            Enter one or more peptide sequences using the 20 standard
            one-letter amino acid codes. Enter each peptide on a separate line.
        </div>
        """, unsafe_allow_html=True)

        def reset_manual_sequence():
            st.session_state["manual_sequence_input"] = ""

        sequence = st.text_area(
            "Peptide sequences",
            placeholder=(
                "For example:\n"
                "KLLKLLLKLLK\n"
                "GIGAVLKVLTTGLPALISWIKRKRQQ\n"
                "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK"
            ),
            height=130,
            label_visibility="collapsed",
            key="manual_sequence_input"
        )

        col_a, col_b = st.columns([3, 1])

        with col_a:
            predict = st.button(
                "▶  Predict",
                use_container_width=True,
                key="manual_predict_button"
            )

        with col_b:
            st.button(
                "↻  Reset",
                use_container_width=True,
                key="manual_reset_button",
                on_click=reset_manual_sequence
            )

        if predict:

            try:

                peptide_list = [
                    seq.strip()
                    for seq in sequence.splitlines()
                    if seq.strip()
                ]

                if not peptide_list:
                    st.warning("Please enter at least one peptide sequence.")

                else:

                    valid_peptides = validate_peptides(peptide_list)

                    results = predict_modelmod2(valid_peptides)

                    display_prediction_results(
                        results,
                        "BPSPred_V2_Manual_Results.csv"
                    )

            except Exception as e:
                st.error(str(e))


    # EXCEL INPUT
    elif input_mode == "📗  Excel":

        col_notification, col_download = st.columns([4, 1])

        with col_notification:

            st.markdown("""
            <div class="mode-description">
                Upload an Excel file containing <b>Sequence</b> column
                with uppercase standard amino acid sequences.
            </div>
            """, unsafe_allow_html=True)

        with col_download:

            sample_excel = pd.DataFrame({
                "Sequence": [
                    "SLFRSPYEK",
                    "IQAIPTYETMMTFFK",
                    "FPHIIVDVRQLEPVL"
                ]
            })

            excel_buffer = BytesIO()

            with pd.ExcelWriter(
                excel_buffer,
                engine="openpyxl"
            ) as writer:

                sample_excel.to_excel(
                    writer,
                    index=False,
                    sheet_name="Sequences"
                )

            st.download_button(
                "📥 Sample Excel",
                data=excel_buffer.getvalue(),
                file_name="BPSPred_V2_Sample_Input.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key="sample_excel_download",
                use_container_width=True,
                type="secondary"
            )

        uploaded_excel = st.file_uploader(
            "Upload Excel file",
            type=["xlsx"],
            key="excel_sequence_upload"
        )

        if uploaded_excel is not None:

            try:

                df_input = pd.read_excel(uploaded_excel)

                st.markdown("### Uploaded Peptide Sequences")

                st.dataframe(
                    df_input,
                    use_container_width=True
                )

                if df_input.empty:
                    st.warning("The uploaded Excel file is empty.")

                else:

                    sequence_column = df_input.columns[0]

                    peptide_list = (
                        df_input[sequence_column]
                        .dropna()
                        .astype(str)
                        .str.strip()
                        .tolist()
                    )

                    st.caption(
                        f"Total sequences detected: {len(peptide_list)}"
                    )

                    if st.button(
                        "▶  Predict",
                        use_container_width=True,
                        key="excel_predict_button"
                    ):

                        valid_peptides = validate_peptides(peptide_list)

                        if not valid_peptides:

                            st.warning(
                                "No valid peptide sequences were found. "
                                "Please check your Excel input."
                            )

                        else:

                            results = predict_modelmod2(valid_peptides)

                            display_prediction_results(
                                results,
                                "BPSPred_V2_Excel_Results.csv"
                            )

            except Exception as e:

                st.error(
                    f"Unable to process the uploaded Excel file: {e}"
                )

                #

    # FASTA INPUT
    elif input_mode == "📑  FASTA":
        col_notification, col_download = st.columns([4, 1])
        with col_notification:

            st.markdown("""
            <div class="mode-description">
                Upload a FASTA (.fasta or .fa) file containing peptide
                sequences with standard FASTA headers.
            </div>
            """, unsafe_allow_html=True)

        with col_download:

            sample_fasta = """>PEP_01
    SLFRSPYEK
    >PEP_02
    IQAIPTYETMMTFFK
    >PEP_03
    FPHIIVDVRQLEPVL
    """

            st.download_button(
                "📥 Sample FASTA",
                data=sample_fasta,
                file_name="BPSPred_V2_Sample_Input.fasta",
                mime="text/plain",
                key="sample_fasta_download",
                use_container_width=True,
                type="secondary"
            )
            
        uploaded_fasta = st.file_uploader(
            "Upload FASTA file",
            type=["fasta", "fa"],
            key="fasta_sequence_upload"
        )

        if uploaded_fasta is not None:

            try:

                fasta_content = uploaded_fasta.getvalue().decode("utf-8-sig")

                fasta_records = []
                current_sequence = ""
                header_found = False

                for line in fasta_content.splitlines():

                    line = line.strip()

                    if not line:
                        continue

                    if line.startswith(">"):

                        if current_sequence:
                            fasta_records.append(current_sequence)

                        current_sequence = ""
                        header_found = True

                    else:

                        if not header_found:
                            raise ValueError(
                                "Invalid FASTA format. Each sequence "
                                "must have a FASTA header beginning with >."
                            )

                        current_sequence += line

                if current_sequence:
                    fasta_records.append(current_sequence)

                if not fasta_records:
                    raise ValueError(
                        "No peptide sequences were detected in the FASTA file."
                    )

                st.markdown("""
                <div style="
                    margin-top:20px;
                    margin-bottom:12px;
                    font-size:19px;
                    font-weight:800;
                    color:#163B59;
                ">
                    Uploaded FASTA Sequences
                </div>
                """, unsafe_allow_html=True)

                st.caption(
                    f"Total sequences detected: {len(fasta_records)}"
                )

                preview_df = pd.DataFrame({
                    "Sl. No.": range(1, len(fasta_records) + 1),
                    "Peptide Sequence": fasta_records
                })

                with st.expander(
                    "👁 Preview Uploaded Sequences",
                    expanded=False
                ):
                    st.dataframe(
                        preview_df,
                        use_container_width=True,
                        hide_index=True
                    )

                if st.button(
                    "▶  Predict Safety Profile",
                    use_container_width=True,
                    key="fasta_predict_button"
                ):

                    with st.spinner(
                        "Validating sequences and generating predictions..."
                    ):

                        valid_peptides = validate_peptides(fasta_records)

                        if not valid_peptides:

                            st.warning(
                                "No valid peptide sequences were found. "
                                "Please check your FASTA input."
                            )

                        else:

                            results = predict_modelmod2(valid_peptides)

                            display_prediction_results(
                                results,
                                "BPSPred_V2_FASTA_Results.csv"
                            )

            except UnicodeDecodeError:

                st.error(
                    "Unable to read the FASTA file. "
                    "Please upload a UTF-8 encoded FASTA file."
                )

            except Exception as e:

                st.error(
                    f"Unable to process the uploaded FASTA file: {e}"
                )

    # FOOTER
    st.markdown("""
    <div style="
        text-align:center;
        margin-top:45px;
        padding:18px 0;
        border-top:1px solid #DCECF2;
        font-size:15px;
        font-weight:700;
        color:#0F4C81;
    ">
        BPSPred
        <span style="margin:0 18px;color:#7AA6C2;">•</span>
        DTC Laboratory
        <span style="margin:0 18px;color:#7AA6C2;">•</span>
        Jadavpur University
    </div>
    """, unsafe_allow_html=True)

#script developed by Somnath Ghosh & Souvik Pore
#Drug Theoritics and Cheminformetics Laboratory
#Jadavpur University, Kolkata, WB, India
#Contact: gsomnath9734@gmail.com & souvikpore123@gmail.com
