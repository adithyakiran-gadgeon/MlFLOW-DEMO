import os
import uuid
from dataclasses import dataclass
from typing import Optional

import mlflow


@dataclass(frozen=True)
class FlowSession:
    session_id: str
    experiment_name: str


def _tracking_uri_from_env() -> Optional[str]:
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    return uri or None


def configure_mlflow(experiment_name: str) -> None:
    tracking_uri = _tracking_uri_from_env()
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    else:
        # Default to local file store under the project directory.
        # MLflow will create ./mlruns automatically.
        pass

    mlflow.set_experiment(experiment_name)


def get_or_create_session_id(existing: Optional[str] = None) -> str:
    if existing:
        return existing
    env_session = os.getenv("FLOW_SESSION_ID", "").strip()
    if env_session:
        return env_session
    return str(uuid.uuid4())


def start_flow_session(experiment_name: str, session_id: Optional[str] = None) -> FlowSession:
    configure_mlflow(experiment_name)
    return FlowSession(
        session_id=get_or_create_session_id(session_id),
        experiment_name=experiment_name,
    )

