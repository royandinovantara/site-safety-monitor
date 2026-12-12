import os
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src import config
from src.api.db import Base, MaterialLog, SessionLocal, Violation, engine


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


app = FastAPI(title="Site Safety & Material Monitor", lifespan=lifespan)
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


class MaterialLogIn(BaseModel):
    camera_id: str
    count: int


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


@app.post("/material-logs", status_code=201)
def create_material_log(body: MaterialLogIn, db: Session = Depends(get_db)):
    db.add(MaterialLog(**body.model_dump()))
    db.commit()
    return {"ok": True}


@app.get("/stats")
def stats(db: Session = Depends(get_db)):
    by_type = db.execute(
        select(Violation.violation_type, func.count()).group_by(Violation.violation_type)
    ).all()
    latest = db.scalars(select(MaterialLog).order_by(MaterialLog.created_at.desc()).limit(1)).first()
    return {
        "violations_by_type": {t: c for t, c in by_type},
        "total_violations": sum(c for _, c in by_type),
        "latest_material_count": latest.count if latest else None,
    }
