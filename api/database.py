import os
import logging
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, Float, String, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger(__name__)

# ── Connection ─────────────────────────────────────────────────────────────
# NEW — crashes loudly if variable is missing
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL environment variable is not set")

engine       = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base         = declarative_base()


# ── Table ──────────────────────────────────────────────────────────────────
class Prediction(Base):
    __tablename__ = "predictions"

    id                  = Column(Integer, primary_key=True, index=True)
    timestamp           = Column(DateTime, default=datetime.utcnow)
    amt_income_total    = Column(Float,   nullable=True)
    amt_credit          = Column(Float,   nullable=True)
    amt_annuity         = Column(Float,   nullable=True)
    amt_goods_price     = Column(Float,   nullable=True)
    code_gender         = Column(Integer, nullable=True)
    flag_own_car        = Column(Integer, nullable=True)
    flag_own_realty     = Column(Integer, nullable=True)
    cnt_children        = Column(Integer, nullable=True)
    days_birth          = Column(Integer, nullable=True)
    days_employed       = Column(Integer, nullable=True)
    default_probability = Column(Float,   nullable=False)
    risk_label          = Column(String,  nullable=False)
    prediction          = Column(Integer, nullable=False)


def create_tables():
    Base.metadata.create_all(bind=engine)
    log.info("Database tables ready")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()