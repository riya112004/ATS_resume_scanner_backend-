import asyncio
import logging

from bson import ObjectId

from recruiter.core.database import db

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("updated_at_migration")


async def migrate_updated_at():
    db.connect_to_mongo()
    try:
        collection = db.db["recruiter's resume"]
        cursor = collection.find({
            "updated_at": {
                "$type": "string",
                "$regex": r"^[0-9a-fA-F]{32}$"
            }
        })

        updated = 0
        skipped = 0
        async for document in cursor:
            document_id = document.get("_id")
            if not isinstance(document_id, ObjectId):
                skipped += 1
                continue

            result = await collection.update_one(
                {"_id": document_id, "updated_at": document["updated_at"]},
                {"$set": {"updated_at": document_id.generation_time}}
            )
            updated += result.modified_count

        logger.info("Updated %s timestamps; skipped %s documents without ObjectId IDs.", updated, skipped)
    finally:
        db.close_mongo_connection()


if __name__ == "__main__":
    asyncio.run(migrate_updated_at())
