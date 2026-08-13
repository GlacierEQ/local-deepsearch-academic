import academic_deepsearch as ads


def test_public_exports_exist():
    for name in ads.__all__:
        assert hasattr(ads, name), name


def test_version():
    assert ads.__version__ == "0.1.0"
