import math
import peptides
import itertools
import numpy as np
import pandas as pd
from collections import Counter

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
VALID_AA = set(AA_ORDER)

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_ORDER_SOCN = "ARNDCEQG HILKMFPSTWYV".replace(" ", "")

_Distance1 = {'GW': 0.923, 'GV': 0.464, 'GT': 0.272, 'GS': 0.158, 'GR': 1.0, 'GQ': 0.467, 'GP': 0.323, 
            'GY': 0.728, 'GG': 0.0, 'GF': 0.727, 'GE': 0.807, 'GD': 0.776, 'GC': 0.312, 
            'GA': 0.206, 'GN': 0.381, 'GM': 0.557, 'GL': 0.591, 'GK': 0.894, 'GI': 0.592, 'GH': 0.769, 
            'ME': 0.879, 'MD': 0.932, 'MG': 0.569, 'MF': 0.182, 'MA': 0.383, 'MC': 0.276, 'MM': 0.0, 'ML': 0.062,
            'MN': 0.447, 'MI': 0.058, 'MH': 0.648, 'MK': 0.884, 'MT': 0.358, 'MW': 0.391, 'MV': 0.12, 'MQ': 0.372, 
            'MP': 0.285, 'MS': 0.417, 'MR': 1.0, 'MY': 0.255, 'FP': 0.42, 'FQ': 0.459, 'FR': 1.0, 'FS': 0.548, 'FT': 0.499, 
            'FV': 0.252, 'FW': 0.207, 'FY': 0.179, 'FA': 0.508, 'FC': 0.405, 'FD': 0.977, 'FE': 0.918, 'FF': 0.0, 'FG': 0.69, 
            'FH': 0.663, 'FI': 0.128, 'FK': 0.903, 'FL': 0.131, 'FM': 0.169, 'FN': 0.541, 'SY': 0.615, 'SS': 0.0, 'SR': 1.0, 
            'SQ': 0.358, 'SP': 0.181, 'SW': 0.827, 'SV': 0.342, 'ST': 0.174, 'SK': 0.883, 'SI': 0.478, 'SH': 0.718, 'SN': 0.289, 
            'SM': 0.44, 'SL': 0.474, 'SC': 0.185, 'SA': 0.1, 'SG': 0.17, 'SF': 0.622, 'SE': 0.812, 'SD': 0.801, 'YI': 0.23, 'YH': 0.678, 
            'YK': 0.904, 'YM': 0.268, 'YL': 0.219, 'YN': 0.512, 'YA': 0.587, 'YC': 0.478, 'YE': 0.932, 'YD': 1.0, 'YG': 0.782, 'YF': 0.202, 
            'YY': 0.0, 'YQ': 0.404, 'YP': 0.444, 'YS': 0.612, 'YR': 0.995, 'YT': 0.557, 'YW': 0.244, 'YV': 0.328, 'LF': 0.139, 'LG': 0.596, 
            'LD': 0.944, 'LE': 0.892, 'LC': 0.296, 'LA': 0.405, 'LN': 0.452, 'LL': 0.0, 'LM': 0.062, 'LK': 0.893, 'LH': 0.653, 'LI': 0.013, 
            'LV': 0.133, 'LW': 0.341, 'LT': 0.397, 'LR': 1.0, 'LS': 0.443, 'LP': 0.309, 'LQ': 0.376, 'LY': 0.205, 'RT': 0.808, 'RV': 0.914, 
            'RW': 1.0, 'RP': 0.796, 'RQ': 0.668, 'RR': 0.0, 'RS': 0.86, 'RY': 0.859, 'RD': 0.305, 'RE': 0.225, 'RF': 0.977, 'RG': 0.928, 
            'RA': 0.919, 'RC': 0.905, 'RL': 0.92, 'RM': 0.908, 'RN': 0.69, 'RH': 0.498, 'RI': 0.929, 'RK': 0.141, 'VH': 0.649, 'VI': 0.135, 
            'EM': 0.83, 'EL': 0.854, 'EN': 0.599, 'EI': 0.86, 'EH': 0.406, 'EK': 0.143, 'EE': 0.0, 'ED': 0.133, 'EG': 0.779, 'EF': 0.932, 
            'EA': 0.79, 'EC': 0.788, 'VM': 0.12, 'EY': 0.837, 'VN': 0.38, 'ET': 0.682, 'EW': 1.0, 'EV': 0.824, 'EQ': 0.598, 'EP': 0.688, 
            'ES': 0.726, 'ER': 0.234, 'VP': 0.212, 'VQ': 0.339, 'VR': 1.0, 'VT': 0.305, 'VW': 0.472, 'KC': 0.871, 'KA': 0.889, 'KG': 0.9, 
            'KF': 0.957, 'KE': 0.149, 'KD': 0.279, 'KK': 0.0, 'KI': 0.899, 'KH': 0.438, 'KN': 0.667, 'KM': 0.871, 'KL': 0.892, 'KS': 0.825, 
            'KR': 0.154, 'KQ': 0.639, 'KP': 0.757, 'KW': 1.0, 'KV': 0.882, 'KT': 0.759, 'KY': 0.848, 'DN': 0.56, 'DL': 0.841, 'DM': 0.819, 
            'DK': 0.249, 'DH': 0.435, 'DI': 0.847, 'DF': 0.924, 'DG': 0.697, 'DD': 0.0, 'DE': 0.124, 'DC': 0.742, 'DA': 0.729, 'DY': 0.836, 
            'DV': 0.797, 'DW': 1.0, 'DT': 0.649, 'DR': 0.295, 'DS': 0.667, 'DP': 0.657, 'DQ': 0.584, 'QQ': 0.0, 'QP': 0.272, 'QS': 0.461, 
            'QR': 1.0, 'QT': 0.389, 'QW': 0.831, 'QV': 0.464, 'QY': 0.522, 'QA': 0.512, 'QC': 0.462, 'QE': 0.861, 'QD': 0.903, 'QG': 0.648, 
            'QF': 0.671, 'QI': 0.532, 'QH': 0.765, 'QK': 0.881, 'QM': 0.505, 'QL': 0.518, 'QN': 0.181, 'WG': 0.829, 'WF': 0.196, 'WE': 0.931, 
            'WD': 1.0, 'WC': 0.56, 'WA': 0.658, 'WN': 0.631, 'WM': 0.344, 'WL': 0.304, 'WK': 0.892, 'WI': 0.305, 'WH': 0.678, 'WW': 0.0, 
            'WV': 0.418, 'WT': 0.638, 'WS': 0.689, 'WR': 0.968, 'WQ': 0.538, 'WP': 0.555, 'WY': 0.204, 'PR': 1.0, 'PS': 0.196, 'PP': 0.0, 
            'PQ': 0.228, 'PV': 0.244, 'PW': 0.72, 'PT': 0.161, 'PY': 0.481, 'PC': 0.179, 'PA': 0.22, 'PF': 0.515, 'PG': 0.376, 'PD': 0.852, 
            'PE': 0.831, 'PK': 0.875, 'PH': 0.696, 'PI': 0.363, 'PN': 0.231, 'PL': 0.357, 'PM': 0.326, 'CK': 0.887, 'CI': 0.304, 'CH': 0.66, 
            'CN': 0.324, 'CM': 0.277, 'CL': 0.301, 'CC': 0.0, 'CA': 0.114, 'CG': 0.32, 'CF': 0.437, 'CE': 0.838, 'CD': 0.847, 'CY': 0.457, 
            'CS': 0.176, 'CR': 1.0, 'CQ': 0.341, 'CP': 0.157, 'CW': 0.639, 'CV': 0.167, 'CT': 0.233, 'IY': 0.213, 'VA': 0.275, 'VC': 0.165, 
            'VD': 0.9, 'VE': 0.867, 'VF': 0.269, 'VG': 0.471, 'IQ': 0.383, 'IP': 0.311, 'IS': 0.443, 'IR': 1.0, 'VL': 0.134, 'IT': 0.396, 
            'IW': 0.339, 'IV': 0.133, 'II': 0.0, 'IH': 0.652, 'IK': 0.892, 'VS': 0.322, 'IM': 0.057, 'IL': 0.013, 'VV': 0.0, 'IN': 0.457, 
            'IA': 0.403, 'VY': 0.31, 'IC': 0.296, 'IE': 0.891, 'ID': 0.942, 'IG': 0.592, 'IF': 0.134, 'HY': 0.821, 'HR': 0.697, 'HS': 0.865, 
            'HP': 0.777, 'HQ': 0.716, 'HV': 0.831, 'HW': 0.981, 'HT': 0.834, 'HK': 0.566, 'HH': 0.0, 'HI': 0.848, 'HN': 0.754, 'HL': 0.842, 
            'HM': 0.825, 'HC': 0.836, 'HA': 0.896, 'HF': 0.907, 'HG': 1.0, 'HD': 0.629, 'HE': 0.547, 'NH': 0.78, 'NI': 0.615, 'NK': 0.891, 
            'NL': 0.603, 'NM': 0.588, 'NN': 0.0, 'NA': 0.424, 'NC': 0.425, 'ND': 0.838, 'NE': 0.835, 'NF': 0.766, 'NG': 0.512, 'NY': 0.641, 
            'NP': 0.266, 'NQ': 0.175, 'NR': 1.0, 'NS': 0.361, 'NT': 0.368, 'NV': 0.503, 'NW': 0.945, 'TY': 0.596, 'TV': 0.345, 'TW': 0.816, 
            'TT': 0.0, 'TR': 1.0, 'TS': 0.185, 'TP': 0.159, 'TQ': 0.322, 'TN': 0.315, 'TL': 0.453, 'TM': 0.403, 'TK': 0.866, 'TH': 0.737, 
            'TI': 0.455, 'TF': 0.604, 'TG': 0.312, 'TD': 0.83, 'TE': 0.812, 'TC': 0.261, 'TA': 0.251, 'AA': 0.0, 'AC': 0.112, 'AE': 0.827, 
            'AD': 0.819, 'AG': 0.208, 'AF': 0.54, 'AI': 0.407, 'AH': 0.696, 'AK': 0.891, 'AM': 0.379, 'AL': 0.406, 'AN': 0.318, 'AQ': 0.372, 
            'AP': 0.191, 'AS': 0.094, 'AR': 1.0, 'AT': 0.22, 'AW': 0.739, 'AV': 0.273, 'AY': 0.552, 'VK': 0.889}

_Distance2 = {'AA': 0, 'AR': 112, 'AN': 111, 'AD': 126, 'AC': 195, 'AQ': 91, 'AE': 107, 'AG': 60, 'AH': 86, 'AI': 94, 'AL': 96, 'AK': 106, 
              'AM': 84, 'AF': 113, 'AP': 27, 'AS': 99, 'AT': 58, 'AW': 148, 'AY': 112, 'AV': 64, 'RA': 112, 'RR': 0, 'RN': 86, 'RD': 96, 
              'RC': 180, 'RQ': 43, 'RE': 54, 'RG': 125, 'RH': 29, 'RI': 97, 'RL': 102, 'RK': 26, 'RM': 91, 'RF': 97, 'RP': 103, 'RS': 110, 
              'RT': 71, 'RW': 101, 'RY': 77, 'RV': 96, 'NA': 111, 'NR': 86, 'NN': 0, 'ND': 23, 'NC': 139, 'NQ': 46, 'NE': 42, 'NG': 80, 
              'NH': 68, 'NI': 149, 'NL': 153, 'NK': 94, 'NM': 142, 'NF': 158, 'NP': 91, 'NS': 46, 'NT': 65, 'NW': 174, 'NY': 143, 'NV': 133, 
              'DA': 126, 'DR': 96, 'DN': 23, 'DD': 0, 'DC': 154, 'DQ': 61, 'DE': 45, 'DG': 94, 'DH': 81, 'DI': 168, 'DL': 172, 'DK': 101, 
              'DM': 160, 'DF': 177, 'DP': 108, 'DS': 65, 'DT': 85, 'DW': 181, 'DY': 160, 'DV': 152, 'CA': 195, 'CR': 180, 'CN': 139, 'CD': 154, 
              'CC': 0, 'CQ': 154, 'CE': 170, 'CG': 159, 'CH': 174, 'CI': 198, 'CL': 198, 'CK': 202, 'CM': 196, 'CF': 205, 'CP': 169, 'CS': 112, 
              'CT': 149, 'CW': 215, 'CY': 194, 'CV': 192, 'QA': 91, 'QR': 43, 'QN': 46, 'QD': 61, 'QC': 154, 'QQ': 0, 'QE': 29, 'QG': 87, 
              'QH': 24, 'QI': 109, 'QL': 113, 'QK': 53, 'QM': 101, 'QF': 116, 'QP': 76, 'QS': 68, 'QT': 42, 'QW': 130, 'QY': 99, 'QV': 96, 
              'EA': 107, 'ER': 54, 'EN': 42, 'ED': 45, 'EC': 170, 'EQ': 29, 'EE': 0, 'EG': 98, 'EH': 40, 'EI': 134, 'EL': 138, 'EK': 56, 
              'EM': 126, 'EF': 140, 'EP': 93, 'ES': 80, 'ET': 65, 'EW': 152, 'EY': 122, 'EV': 121, 'GA': 60, 'GR': 125, 'GN': 80, 'GD': 94, 
              'GC': 159, 'GQ': 87, 'GE': 98, 'GG': 0, 'GH': 98, 'GI': 135, 'GL': 138, 'GK': 127, 'GM': 127, 'GF': 153, 'GP': 42, 'GS': 56, 
              'GT': 59, 'GW': 184, 'GY': 147, 'GV': 109, 'HA': 86, 'HR': 29, 'HN': 68, 'HD': 81, 'HC': 174, 'HQ': 24, 'HE': 40, 'HG': 98, 
              'HH': 0, 'HI': 94, 'HL': 99, 'HK': 32, 'HM': 87, 'HF': 100, 'HP': 77, 'HS': 89, 'HT': 47, 'HW': 115, 'HY': 83, 'HV': 84, 'IA': 94, 
              'IR': 97, 'IN': 149, 'ID': 168, 'IC': 198, 'IQ': 109, 'IE': 134, 'IG': 135, 'IH': 94, 'II': 0, 'IL': 5, 'IK': 102, 'IM': 10, 
              'IF': 21, 'IP': 95, 'IS': 142, 'IT': 89, 'IW': 61, 'IY': 33, 'IV': 29, 'LA': 96, 'LR': 102, 'LN': 153, 'LD': 172, 'LC': 198, 
              'LQ': 113, 'LE': 138, 'LG': 138, 'LH': 99, 'LI': 5, 'LL': 0, 'LK': 107, 'LM': 15, 'LF': 22, 'LP': 98, 'LS': 145, 'LT': 92, 
              'LW': 61, 'LY': 36, 'LV': 32, 'KA': 106, 'KR': 26, 'KN': 94, 'KD': 101, 'KC': 202, 'KQ': 53, 'KE': 56, 'KG': 127, 'KH': 32, 
              'KI': 102, 'KL': 107, 'KK': 0, 'KM': 95, 'KF': 102, 'KP': 103, 'KS': 121, 'KT': 78, 'KW': 110, 'KY': 85, 'KV': 97, 'MA': 84, 
              'MR': 91, 'MN': 142, 'MD': 160, 'MC': 196, 'MQ': 101, 'ME': 126, 'MG': 127, 'MH': 87, 'MI': 10, 'ML': 15, 'MK': 95, 'MM': 0, 
              'MF': 28, 'MP': 87, 'MS': 135, 'MT': 81, 'MW': 67, 'MY': 36, 'MV': 21, 'FA': 113, 'FR': 97, 'FN': 158, 'FD': 177, 'FC': 205, 
              'FQ': 116, 'FE': 140, 'FG': 153, 'FH': 100, 'FI': 21, 'FL': 22, 'FK': 102, 'FM': 28, 'FF': 0, 'FP': 114, 'FS': 155, 'FT': 103, 
              'FW': 40, 'FY': 22, 'FV': 50, 'PA': 27, 'PR': 103, 'PN': 91, 'PD': 108, 'PC': 169, 'PQ': 76, 'PE': 93, 'PG': 42, 'PH': 77, 
              'PI': 95, 'PL': 98, 'PK': 103, 'PM': 87, 'PF': 114, 'PP': 0, 'PS': 74, 'PT': 38, 'PW': 147, 'PY': 110, 'PV': 68, 'SA': 99, 
              'SR': 110, 'SN': 46, 'SD': 65, 'SC': 112, 'SQ': 68, 'SE': 80, 'SG': 56, 'SH': 89, 'SI': 142, 'SL': 145, 'SK': 121, 'SM': 135, 
              'SF': 155, 'SP': 74, 'SS': 0, 'ST': 58, 'SW': 177, 'SY': 144, 'SV': 124, 'TA': 58, 'TR': 71, 'TN': 65, 'TD': 85, 'TC': 149, 
              'TQ': 42, 'TE': 65, 'TG': 59, 'TH': 47, 'TI': 89, 'TL': 92, 'TK': 78, 'TM': 81, 'TF': 103, 'TP': 38, 'TS': 58, 'TT': 0, 
              'TW': 128, 'TY': 92, 'TV': 69, 'WA': 148, 'WR': 101, 'WN': 174, 'WD': 181, 'WC': 215, 'WQ': 130, 'WE': 152, 'WG': 184, 
              'WH': 115, 'WI': 61, 'WL': 61, 'WK': 110, 'WM': 67, 'WF': 40, 'WP': 147, 'WS': 177, 'WT': 128, 'WW': 0, 'WY': 37, 'WV': 88, 
              'YA': 112, 'YR': 77, 'YN': 143, 'YD': 160, 'YC': 194, 'YQ': 99, 'YE': 122, 'YG': 147, 'YH': 83, 'YI': 33, 'YL': 36, 'YK': 85, 
              'YM': 36, 'YF': 22, 'YP': 110, 'YS': 144, 'YT': 92, 'YW': 37, 'YY': 0, 'YV': 55, 'VA': 64, 'VR': 96, 'VN': 133, 'VD': 152, 
              'VC': 192, 'VQ': 96, 'VE': 121, 'VG': 109, 'VH': 84, 'VI': 29, 'VL': 32, 'VK': 97, 'VM': 21, 'VF': 50, 'VP': 68, 'VS': 124, 
              'VT': 69, 'VW': 88, 'VY': 55, 'VV': 0}

def calculate_aac(seq):
    return {f"AAC_{aa}": seq.count(aa) / len(seq) for aa in AA}

def calculate_dde(seq):
    codons = {
        'A': 4, 'C': 2, 'D': 2, 'E': 2, 'F': 2,
        'G': 4, 'H': 2, 'I': 3, 'K': 2, 'L': 6,
        'M': 1, 'N': 2, 'P': 4, 'Q': 2, 'R': 6,
        'S': 6, 'T': 4, 'V': 4, 'W': 1, 'Y': 2
    }
    pairs = [a + b for a in AA for b in AA]
    observed = {pair: 0 for pair in pairs}
    for i in range(len(seq) - 1):
        observed[seq[i:i + 2]] += 1
    total = len(seq) - 1
    result = {}
    for pair in pairs:
        expected = (codons[pair[0]] / 61) * (codons[pair[1]] / 61)
        variance = expected * (1 - expected) / total
        frequency = observed[pair] / total
        result[f"DDE_{pair}"] = (frequency - expected) / math.sqrt(variance)
    return result

def calculate_gdpc(seq):
    groups = {
        'aliphatic': 'GAVLMI', 'aromatic': 'FYW',
        'positivecharged': 'KRH', 'negativecharged': 'DE',
        'uncharged': 'STCPNQ'
    }
    aa_group = {aa: group for group, residues in groups.items() for aa in residues}
    pairs = [f"{g1}.{g2}" for g1 in groups for g2 in groups]
    counts = dict.fromkeys(pairs, 0)
    for i in range(len(seq) - 1):
        pair = f"{aa_group[seq[i]]}.{aa_group[seq[i + 1]]}"
        counts[pair] += 1
    total = len(seq) - 1
    return {pair: count / total for pair, count in counts.items()}

def calculate_gaac(seq):
    groups = {
        'aliphatic': 'GAVLMI', 'aromatic': 'FYW',
        'postivecharge': 'KRH', 'negativecharge': 'DE',
        'uncharge': 'STCPNQ'
    }
    return {name: sum(seq.count(aa) for aa in residues) / len(seq)
            for name, residues in groups.items()}

def get_sequence_order_coupling_number(seq, lag, distance_matrix):
    return sum(
        distance_matrix[seq[i] + seq[i + lag]] ** 2
        for i in range(len(seq) - lag)
    )

def calculate_socn_qso(seq, maxlag=1, weight=0.1):
    sw = get_sequence_order_coupling_number(seq, 1, _Distance1)
    gm = get_sequence_order_coupling_number(seq, 1, _Distance2)

    result = {
        "SOCNSW_lag1": sw,
        "SOCNGM_lag1": gm
    }

    for prefix, distance_matrix in [("QSOSW", _Distance1), ("QSOGM", _Distance2)]:
        tau = [
            get_sequence_order_coupling_number(seq, lag, distance_matrix)
            for lag in range(1, maxlag + 1)
        ]
        denominator = 1 + weight * sum(tau)

        for aa in AA_ORDER_SOCN:
            result[f"{prefix}_{aa}"] = (seq.count(aa) / len(seq)) / denominator

        for lag, value in enumerate(tau, start=1):
            result[f"{prefix}_lag{lag}"] = weight * value / denominator

    return result

POLAR = set("CDEHKNQRSTY")

def calculate_peptide_desc(seq):
    pep = peptides.Peptide(seq)
    desc = pep.descriptors()
    desc["Aliphatic_index"] = pep.aliphatic_index()
    desc["Instability_index"] = pep.instability_index()
    desc["Net_charge_pH7"] = pep.charge(pH=7)
    desc["Isoelectric_point"] = pep.isoelectric_point()
    desc["Molecular_weight"] = pep.molecular_weight()
    desc["Boman_index"] = pep.boman()
    desc["GRAVY_index"] = pep.hydrophobicity()
    desc["Entropy"] = pep.entropy()
    desc["Polar_count"] = sum(aa in POLAR for aa in seq) / len(seq)
    desc["Nonpolar_count"] = sum(aa not in POLAR for aa in seq) / len(seq)
    return desc

ATOM_COUNTS = {
    "A":[3,7,1,2,0], "R":[6,14,4,2,0],
    "N":[4,8,2,3,0], "D":[4,7,1,4,0],
    "C":[3,7,1,2,1], "Q":[5,10,2,3,0],
    "E":[5,9,1,4,0], "G":[2,5,1,2,0],
    "H":[6,9,3,2,0], "I":[6,13,1,2,0],
    "L":[6,13,1,2,0], "K":[6,14,2,2,0],
    "M":[5,11,1,2,1], "F":[9,11,1,2,0],
    "P":[5,9,1,2,0], "S":[3,7,1,3,0],
    "T":[4,9,1,3,0], "W":[11,13,2,2,0],
    "Y":[9,12,1,3,0], "V":[5,11,1,2,0]
}

ATC_HEADERS = ["ATC_C", "ATC_H", "ATC_N", "ATC_O", "ATC_S"]

def calculate_atc(seq):
    total = np.sum([ATOM_COUNTS[aa.upper()] for aa in seq], axis=0)
    total_atoms = np.sum(total)

    if total_atoms == 0:
        return [0] * 5

    values = [
        total[0] / total_atoms * 100,
        total[3] / total_atoms * 100,
        total[1] / total_atoms * 100,
        total[2] / total_atoms * 100,
        total[4] / total_atoms * 100
    ]

    return [round(x, 2) for x in values]

BOND_COUNTS = {
    "G":[9,5,8,1], "S":[13,7,12,1],
    "A":[12,7,11,1], "D":[15,7,13,2],
    "N":[16,8,14,2], "T":[16,9,15,1],
    "P":[17,9,16,1], "E":[18,9,16,2],
    "V":[18,11,17,1], "Q":[19,10,17,2],
    "M":[19,11,18,1], "H":[20,9,17,3],
    "I":[21,13,20,1], "Y":[24,11,20,4],
    "L":[21,13,20,1], "K":[23,14,22,1],
    "W":[28,12,23,5], "F":[23,11,19,4],
    "C":[25,12,23,2], "R":[25,14,23,2]
}

BTC_HEADERS = ["BTC_T", "BTC_H", "BTC_S", "BTC_D"]

def calculate_btc(seq):
    values = np.sum([BOND_COUNTS[aa.upper()] for aa in seq], axis=0)
    return values.tolist()

PCP_HEADERS = [
    "PCP_PC","PCP_NC","PCP_NE","PCP_PO","PCP_NP",
    "PCP_AL","PCP_CY","PCP_AR","PCP_AC","PCP_BS",
    "PCP_NE_pH","PCP_HB","PCP_HL","PCP_NT","PCP_HX",
    "PCP_SC","PCP_SS_HE","PCP_SS_ST","PCP_SS_CO",
    "PCP_SA_BU","PCP_SA_EX","PCP_SA_IN","PCP_TN",
    "PCP_SM","PCP_LR","PCP_Z1","PCP_Z2","PCP_Z3",
    "PCP_Z4","PCP_Z5"
]

PCP_MATRIX = np.array([
[0,0,0,0,0,0,1,0,1,0,0,0,0,0,1,0,0,0,0,0],
[0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
[1,1,0,0,1,1,0,1,0,1,1,1,1,1,0,1,1,1,1,1],
[0,1,0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,0,0,1],
[1,0,0,0,1,1,0,1,0,1,1,0,1,0,0,0,0,1,1,0],
[1,0,0,0,0,1,0,1,0,1,0,0,1,0,0,0,0,1,0,0],
[0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0],
[0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1],
[0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],
[0,0,0,0,0,0,1,0,1,0,0,0,0,0,1,0,0,0,0,0],
[1,1,0,0,1,1,0,1,0,1,1,1,1,1,0,1,1,1,1,1],
[1,1,0,0,1,0,0,1,0,1,1,0,1,0,0,0,1,1,1,0],
[0,0,0,0,0,0,1,0,1,0,0,1,1,0,1,0,0,0,0,0],
[0,0,1,1,0,1,0,0,0,0,0,0,0,1,0,1,1,0,0,0],
[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,0,0,0],
[0,1,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0],
[1,0,0,1,0,0,1,0,1,1,1,0,0,1,1,0,0,0,0,0],
[0,1,0,0,1,0,0,1,0,0,0,0,0,0,0,0,1,1,1,1],
[0,0,1,0,0,1,0,0,0,0,0,1,1,0,0,1,0,0,0,0],
[1,1,0,0,1,1,0,1,0,1,0,0,0,0,0,0,0,1,1,0],
[0,0,1,1,0,0,0,0,1,0,0,1,1,1,0,0,0,0,0,0],
[0,0,0,0,0,0,1,0,0,0,1,0,1,0,0,1,1,0,0,1],
[1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,1,0,0,0,0],
[1,1,1,0,0,1,0,0,0,0,0,1,1,0,0,1,1,1,0,0],
[0,0,0,1,1,0,1,1,1,1,1,0,0,1,1,0,0,0,1,1],
[0.24,0.84,3.98,3.11,-4.22,2.05,2.47,-3.89,2.29,-4.28,-2.85,3.05,-1.66,1.75,3.52,2.39,0.75,-2.59,-4.36,-2.54],
[-2.32,-1.67,0.93,0.26,1.94,-4.06,1.95,-1.73,0.89,-1.30,-0.22,1.62,0.27,0.50,2.50,-1.07,-2.18,-2.64,3.94,2.44],
[0.60,3.71,1.93,-0.11,1.06,0.36,0.26,-1.71,-2.49,-1.49,0.47,1.04,1.84,-1.44,-3.50,1.15,-1.12,-1.54,0.59,0.43],
[-0.14,0.18,-2.46,-3.04,0.54,-0.82,3.90,-0.84,1.49,-0.72,1.94,-1.15,0.70,-1.34,1.99,-1.39,-1.46,-0.85,3.44,0.04],
[1.30,-2.65,0.75,-0.25,-0.62,-0.38,0.09,0.26,0.31,0.84,-0.98,-1.61,2.00,0.66,-0.17,0.67,-0.40,-0.02,-1.59,-1.47]
], dtype=float)

def calculate_pcp(seq):
    indices = [AA_ORDER.index(aa.upper()) for aa in seq]
    return np.round(np.mean(PCP_MATRIX[:, indices], axis=1), 3).tolist()

RRI_HEADERS = [f"RRI_{aa}" for aa in AA_ORDER]

def calculate_rri_all(sequences):
    results = []
    count = 0
    x = 0

    for seq in sequences:
        row = []

        for aa in AA_ORDER:
            cc = []

            for residue in seq:
                if residue.upper() == aa:
                    count += 1
                    cc.append(count)
                else:
                    count = 0

            while x < len(cc):
                if x + 1 < len(cc):
                    if cc[x] != cc[x + 1]:
                        if cc[x] < cc[x + 1]:
                            cc[x] = 0
                x += 1

            cc1 = [v for v in cc if v != 0]
            cc2 = [v * v for v in cc if v != 0]

            denominator = sum(cc1)
            value = sum(cc2) / denominator if denominator else 0

            row.append(round(value, 2))

        results.append(row)

    return results

def calculate_sep(seq):
    counts = Counter(aa.upper() for aa in seq)
    length = len(seq)

    entropy = -sum(
        (n / length) * math.log2(n / length)
        for n in counts.values()
    )

    return round(entropy, 3)

SER_HEADERS = [f"SER_{aa}" for aa in AA_ORDER]

def calculate_ser(seq):
    counts = Counter(aa.upper() for aa in seq)
    length = len(seq)
    values = []

    for aa in AA_ORDER:
        frequency = counts.get(aa, 0)

        if frequency == 0:
            value = 0
        else:
            p = frequency / length
            value = p * math.log2(p)

        values.append(round(value, 3))

    return values

SPC_HEADERS = [
    "SEP_PC","SEP_NC","SEP_NE","SEP_PO","SEP_NP",
    "SEP_AL","SEP_CY","SEP_AR","SEP_AC","SEP_BS",
    "SEP_NE_pH","SEP_HB","SEP_HL","SEP_NT","SEP_HX",
    "SEP_SC","SEP_SS_HE","SEP_SS_ST","SEP_SS_CO",
    "SEP_SA_BU","SEP_SA_EX","SEP_SA_IN","SEP_TN",
    "SEP_SM","SEP_LR"
]

def calculate_spc(seq):
    indices = [AA_ORDER.index(aa.upper()) for aa in seq]
    proportions = np.mean(PCP_MATRIX[:25, indices], axis=1)

    values = []

    for p in proportions:
        if p == 0 or p == 1:
            entropy = 0
        else:
            entropy = -(
                p * math.log2(p) +
                (1-p) * math.log2(1-p)
            )

        values.append(round(entropy, 3))

    return values

AA_GROUP = {
    "A":"1", "G":"1", "V":"1",
    "I":"2", "L":"2", "F":"2", "P":"2",
    "Y":"3", "M":"3", "T":"3", "S":"3",
    "H":"4", "N":"4", "Q":"4", "W":"4",
    "R":"5", "K":"5",
    "D":"6", "E":"6",
    "C":"7"
}

TRIADS = [
    "".join(x)
    for x in itertools.product("1234567", repeat=3)
]

CTC_HEADERS = [f"CTC_{x}" for x in TRIADS]

def calculate_ctc(seq):
    grouped = "".join(AA_GROUP[aa.upper()] for aa in seq)

    counts = []

    for triad in TRIADS:
        count = sum(
            grouped[i:i+3] == triad
            for i in range(len(grouped)-2)
        )
        counts.append(count)

    minimum = min(counts)
    maximum = max(counts)

    if maximum == 0:
        return [0] * 343

    return [
        round((count-minimum)/maximum, 3)
        for count in counts
    ]

DDR_HEADERS = [f"DDR_{aa}" for aa in AA_ORDER]

def calculate_ddr(seq):
    values = []

    for aa in AA_ORDER:
        positions = [
            i for i, residue in enumerate(seq)
            if residue.upper() == aa
        ]

        if not positions:
            values.append(0)
            continue

        distances = []
        distances.append(positions[0])

        for i in range(len(positions)-1):
            distances.append(
                positions[i+1] - positions[i] - 1
            )

        distances.append(len(seq)-1-positions[-1])

        numerator = sum(d**2 for d in distances)
        denominator = sum(distances) + 1

        values.append(round(numerator/denominator, 2))

    return values

def calculate_all_descriptors(sequences):
    sequences = list(sequences)
    if not sequences:
        raise ValueError("No peptide sequences provided.")

    dde_df = pd.DataFrame(
        [calculate_dde(s) for s in sequences]
    )
    gdpc_df = pd.DataFrame(
        [calculate_gdpc(s) for s in sequences]
    )
    gaac_df = pd.DataFrame(
        [calculate_gaac(s) for s in sequences]
    )
    socn_qso_df = pd.DataFrame(
        [calculate_socn_qso(s) for s in sequences]
    )
    peptide_df = pd.DataFrame(
        [calculate_peptide_desc(s) for s in sequences]
    )
    length_df = pd.DataFrame({
        "Sequence length": [len(s) for s in sequences]
    })
    code1_df = pd.concat(
        [
            dde_df,
            gdpc_df,
            gaac_df,
            socn_qso_df,
            peptide_df,
            length_df
        ],
        axis=1
    )

    atc = [calculate_atc(s) for s in sequences]
    btc = [calculate_btc(s) for s in sequences]
    pcp = [calculate_pcp(s) for s in sequences]

    rri = calculate_rri_all(sequences)

    ddr = [calculate_ddr(s) for s in sequences]
    sep = [calculate_sep(s) for s in sequences]
    ser = [calculate_ser(s) for s in sequences]
    spc = [calculate_spc(s) for s in sequences]
    ctc = [calculate_ctc(s) for s in sequences]

    code2_feature_sets = [
        (ATC_HEADERS, atc),
        (BTC_HEADERS, btc),
        (PCP_HEADERS, pcp),
        (RRI_HEADERS, rri),
        (DDR_HEADERS, ddr),
        (["SEP"], [[x] for x in sep]),
        (SER_HEADERS, ser),
        (SPC_HEADERS, spc),
        (CTC_HEADERS, ctc)
    ]

    code2_tables = [
        pd.DataFrame(values, columns=headers)
        for headers, values in code2_feature_sets
    ]

    code2_df = pd.concat(code2_tables, axis=1)

    final_df = pd.concat([code1_df, code2_df], axis=1)

    final_df.index = range(len(final_df))
    return final_df
