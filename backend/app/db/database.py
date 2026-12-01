from collections.abc import Generator
from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _build_engine(url: str):
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, future=True)


engine = _build_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    """Create tables if they do not exist (PostgreSQL/PostGIS or local SQLite fallback)."""
    if engine.dialect.name == "postgresql":
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_db_health() -> dict[str, object]:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            postgis_ok = False
            if engine.dialect.name == "postgresql":
                res = conn.execute(text("SELECT PostGIS_Version()")).scalar()
                postgis_ok = bool(res)
        return {"db_ok": True, "dialect": engine.dialect.name, "postgis_ok": postgis_ok}
    except Exception as exc:
        return {"db_ok": False, "dialect": engine.dialect.name, "postgis_ok": False, "error": str(exc)}
