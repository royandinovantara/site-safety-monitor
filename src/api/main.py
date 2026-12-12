import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src import config
from src.api.db import Base, SessionLocal, TrafficLog, Violation, engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Retry: the database container may still be starting up
    for attempt in range(10):
        try:
            Base.metadata.create_all(engine)
            break
        except Exception as e:
            print(f"DB not ready ({e}); retry {attempt + 1}/10")
            time.sleep(2)
    yield


app = FastAPI(title="Motorcycle Helmet Detection API", lifespan=lifespan)
os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
app.mount("/snapshots", StaticFiles(directory=config.SNAPSHOT_DIR), name="snapshots")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class ViolationIn(BaseModel):
    camera_id: str
    violation_type: str
    confidence: float
    image_file: str


class TrafficLogIn(BaseModel):
    camera_id: str
    motorcycles: int
    with_helmet: int
    no_helmet: int


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/violations", status_code=201)
def create_violation(body: ViolationIn, db: Session = Depends(get_db)):
    row = Violation(**body.model_dump())
    db.add(row)
    db.commit()
    return {"id": row.id}


@app.get("/violations")
def list_violations(limit: int = 50, db: Session = Depends(get_db)):
    rows = db.scalars(select(Violation).order_by(Violation.created_at.desc()).limit(limit)).all()
    return [
        {
            "id": r.id,
            "created_at": r.created_at,
            "camera_id": r.camera_id,
            "violation_type": r.violation_type,
            "confidence": r.confidence,
            "image_url": f"/snapshots/{r.image_file}",
        }
        for r in rows
    ]


@app.post("/traffic-logs", status_code=201)
def create_traffic_log(body: TrafficLogIn, db: Session = Depends(get_db)):
    db.add(TrafficLog(**body.model_dump()))
    db.commit()
    return {"ok": True}


@app.get("/stats")
def stats(db: Session = Depends(get_db)):
    total_violations = db.scalar(select(func.count()).select_from(Violation)) or 0
    motos, helmet, no_helmet = db.execute(
        select(
            func.coalesce(func.sum(TrafficLog.motorcycles), 0),
            func.coalesce(func.sum(TrafficLog.with_helmet), 0),
            func.coalesce(func.sum(TrafficLog.no_helmet), 0),
        )
    ).one()
    riders = helmet + no_helmet
    return {
        "total_violations": total_violations,
        "motorcycles_counted": int(motos),
        "riders_with_helmet": int(helmet),
        "riders_without_helmet": int(no_helmet),
        "helmet_compliance_rate": round(helmet / riders, 3) if riders else None,
    }
