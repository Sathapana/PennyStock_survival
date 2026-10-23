import pytest

from penny_hazard.reference import security_kind


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("Resonant Inc. Common Stock", "common"),
        ("SomaLogic, Inc. Warrant", "warrant"),
        ("CM Life Sciences, Inc. Unit", "unit"),
        ("Acme Acquisition Corp. Rights", "right"),
        ("Foo Bank 6.25% Series A Preferred Stock", "preferred"),
        ("ProShares Ultra QQQ", "fund"),
        ("BlackRock Maryland Municipal Bond Trust", "fund"),
        ("BHP Group Limited American Depositary Shares (Each repr", "adr"),
        ("Stifel Financial Corp. Depositary Shares, Each Represen", "preferred"),
        ("Gladstone Investment Corporation 8.00% Notes due 2028", "debt"),
        ("Prudential Financial, Inc. 5.950% Junior Subordinated N", "debt"),
        ("SunocoCorp LLC Common Units", "common"),
        ("Omnichannel Acquisition Corp. Units, each consisting of", "unit"),
        ("", "unknown"),
        ("   ", "unknown"),
    ],
)
def test_security_kind(name, kind):
    assert security_kind(name) == kind
