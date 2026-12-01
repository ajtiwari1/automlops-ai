
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, declarative_base

from config import settings


engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def check_database():
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
    return True


def create_tables():
    # Import the models package so SQLAlchemy registers all table definitions.
    import models.models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    return list(Base.metadata.tables.keys())


def get_database_tables():
    with engine.connect() as connection:
        return inspect(connection).get_table_names()

