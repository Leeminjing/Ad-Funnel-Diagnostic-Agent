import pytest
import yaml

from ad_funnel.composition import _Config


@pytest.mark.parametrize(
    "gateway",
    [
        "",
        """
gateway:
  recommendation_url:
  experiment_url:
  engineering_url:
""",
    ],
)
def test_platform_addresses_can_be_blank(gateway):
    config = _Config.model_validate(
        yaml.safe_load(
            """
artifacts:
  postgres_dsn: postgresql://postgres@localhost/ad_funnel
orchestration:
  temporal_address: localhost:7233
knowledge:
  opensearch_url: http://localhost:9200
"""
            + gateway
        )
    )
    assert config.gateway.model_dump() == {
        "recommendation_url": None,
        "experiment_url": None,
        "engineering_url": None,
    }
