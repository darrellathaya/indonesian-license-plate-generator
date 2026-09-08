"""Indonesian vehicle registration region codes.

Standard civilian region prefixes as used on Indonesian plates. Names are the
commonly associated area, kept short — they document the code, they are not
rendered on plates.
"""

from __future__ import annotations

REGION_CODES: dict[str, str] = {
    # Java
    "A": "Banten",
    "B": "Jakarta Raya (Jakarta, Depok, Bekasi, Tangerang)",
    "D": "Bandung Raya",
    "E": "Cirebon",
    "F": "Bogor, Sukabumi, Cianjur",
    "G": "Pekalongan, Tegal, Brebes",
    "H": "Semarang Raya",
    "K": "Pati, Kudus, Jepara",
    "L": "Surabaya",
    "M": "Madura",
    "N": "Malang, Pasuruan, Probolinggo",
    "P": "Besuki (Jember, Banyuwangi)",
    "R": "Banyumas, Cilacap",
    "S": "Bojonegoro, Tuban, Mojokerto",
    "T": "Karawang, Purwakarta, Subang",
    "W": "Sidoarjo, Gresik",
    "Z": "Garut, Tasikmalaya, Sumedang",
    "AA": "Kedu (Magelang, Kebumen)",
    "AB": "Yogyakarta",
    "AD": "Surakarta (Solo Raya)",
    "AE": "Madiun, Ngawi, Ponorogo",
    "AG": "Kediri, Blitar, Tulungagung",
    # Sumatra
    "BA": "Sumatera Barat",
    "BB": "Tapanuli",
    "BD": "Bengkulu",
    "BE": "Lampung",
    "BG": "Sumatera Selatan",
    "BH": "Jambi",
    "BK": "Sumatera Utara (Medan)",
    "BL": "Aceh",
    "BM": "Riau",
    "BN": "Kepulauan Bangka Belitung",
    "BP": "Kepulauan Riau",
    # Kalimantan
    "DA": "Kalimantan Selatan",
    "KB": "Kalimantan Barat",
    "KH": "Kalimantan Tengah",
    "KT": "Kalimantan Timur",
    "KU": "Kalimantan Utara",
    # Sulawesi
    "DB": "Sulawesi Utara (Manado)",
    "DC": "Sulawesi Barat",
    "DD": "Sulawesi Selatan (Makassar)",
    "DL": "Sitaro, Sangihe, Talaud",
    "DM": "Gorontalo",
    "DN": "Sulawesi Tengah",
    "DP": "Sulawesi Selatan (Parepare)",
    "DT": "Sulawesi Tenggara",
    "DW": "Sulawesi Selatan (Bone)",
    # Bali and Nusa Tenggara
    "DK": "Bali",
    "DR": "NTB (Lombok, Mataram)",
    "EA": "NTB (Sumbawa)",
    "DH": "NTT (Kupang, Timor)",
    "EB": "NTT (Flores)",
    "ED": "NTT (Sumba)",
    # Maluku and Papua
    "DE": "Maluku",
    "DG": "Maluku Utara",
    "PA": "Papua",
    "PB": "Papua Barat",
}

# Rough population-based sampling heuristic: Jakarta metro dominates traffic
# imagery, large-metro codes follow, everything else is a long tail. Fully
# overridable via ContentConfig.region_weights.
DEFAULT_REGION_WEIGHTS: dict[str, float] = {
    code: 1.0 for code in REGION_CODES
} | {
    "B": 8.0,
    "D": 3.0,
    "F": 3.0,
    "L": 3.0,
    "E": 2.0,
    "H": 2.0,
    "N": 2.0,
    "T": 2.0,
    "W": 2.0,
    "Z": 2.0,
    "AB": 2.0,
    "AD": 2.0,
    "BK": 2.0,
    "BG": 2.0,
    "BE": 2.0,
    "DD": 2.0,
    "DK": 2.0,
}
