import pydicom
from pydicom.data import Dataset

PHI_TAGS = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientSex",
    "PatientAge", "PatientAddress", "PatientTelephoneNumbers",
    "InstitutionName", "InstitutionAddress", "ReferringPhysicianName",
    "PerformingPhysicianName", "OperatorsName", "PhysiciansOfRecord",
    "RequestingPhysician", "RequestedProcedureDescription",
    "ScheduledPerformingPhysicianName", "StudyID", "AccessionNumber",
]


def deidentify_dicom(input_path: str, output_path: str) -> str:
    ds = pydicom.dcmread(input_path)
    for tag in PHI_TAGS:
        if hasattr(ds, tag):
            setattr(ds, tag, "")
    pydicom.dcmwrite(output_path, ds)
    return output_path
