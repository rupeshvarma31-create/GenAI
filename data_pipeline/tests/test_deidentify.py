import pytest
import pydicom
from pydicom.data import get_testfiles_name
from pathlib import Path
import tempfile
import os
from data_pipeline.deidentify import deidentify_dicom, PHI_TAGS

def make_test_dicom(path: str) -> str:
    ds = pydicom.Dataset()
    ds.PatientName = "John Doe"
    ds.PatientID = "123456"
    ds.PatientBirthDate = "19800101"
    ds.PatientSex = "M"
    ds.InstitutionName = "Test Hospital"
    ds.StudyDate = "20240101"
    ds.Modality = "MR"
    ds.file_meta = pydicom.Dataset()
    ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
    ds.file_meta.MediaStorageSOPInstanceUID = "1.2.3"
    ds.file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.1"
    ds.is_implicit_VR = False
    ds.is_little_endian = True
    pydicom.dcmwrite(path, ds)
    return path

def test_phi_tags_are_removed():
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "phi.dcm")
        dst = os.path.join(tmpdir, "clean.dcm")
        make_test_dicom(src)
        deidentify_dicom(src, dst)
        clean = pydicom.dcmread(dst)
        assert not hasattr(clean, "PatientName") or str(clean.PatientName) == ""
        assert not hasattr(clean, "PatientID") or str(clean.PatientID) == ""
        assert not hasattr(clean, "PatientBirthDate") or str(clean.PatientBirthDate) == ""
        assert not hasattr(clean, "InstitutionName") or str(clean.InstitutionName) == ""

def test_non_phi_tags_are_preserved():
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "phi.dcm")
        dst = os.path.join(tmpdir, "clean.dcm")
        make_test_dicom(src)
        deidentify_dicom(src, dst)
        clean = pydicom.dcmread(dst)
        assert clean.Modality == "MR"
        assert clean.StudyDate == "20240101"

def test_returns_output_path():
    with tempfile.TemporaryDirectory() as tmpdir:
        src = os.path.join(tmpdir, "phi.dcm")
        dst = os.path.join(tmpdir, "clean.dcm")
        make_test_dicom(src)
        result = deidentify_dicom(src, dst)
        assert result == dst
        assert Path(dst).exists()
