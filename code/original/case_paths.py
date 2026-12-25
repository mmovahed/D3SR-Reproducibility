"""Presentation paths; source identifiers are retained in scientific logs."""
import os

SOURCE_TO_MANUSCRIPT = {"Case1": 1, "Case3": 2, "Case4": 3,
                        "Case5": 4, "Case6": 5, "Case7": 6}


def source_case_folder(source_case):
    """Map a historical source ID to its manuscript-numbered active folder."""
    key = "Case%d" % source_case if isinstance(source_case, int) else source_case
    return "Case%d" % SOURCE_TO_MANUSCRIPT[key]


def case_output_directory(source_case):
    if source_case == "Case2":
        return os.path.join("archive", "SourceCase2")
    return os.path.join("Fokker_Plank", source_case_folder(source_case))
