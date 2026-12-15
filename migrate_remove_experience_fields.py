import argparse
import asyncio
import logging

from recruiter.core.database import db

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("remove_experience_fields_migration")

COLLECTION_NAME = "recruiter's resume"
FIELDS_TO_REMOVE = (
    "extracted_data.work_experience",
    "extracted_data.experience_months",
    "extracted_data.parse_warnings",
    "extracted_data.total_experience_stated",
)


async def migrate_experience_fields(apply: bool = False):
    db.connect_to_mongo()
    try:
        collection = db.db[COLLECTION_NAME]
        query = {"$or": [{field: {"$exists": True}} for field in FIELDS_TO_REMOVE]}
        matching_count = await collection.count_documents(query)

        if not apply:
            logger.info(
                "Dry run: %s documents contain fields to remove. "
                "Re-run with --apply to update them.",
                matching_count,
            )
            return

        result = await collection.update_many(
            query,
            {"$unset": {field: "" for field in FIELDS_TO_REMOVE}},
        )
        logger.info("Removed fields from %s documents.", result.modified_count)
    finally:
        db.close_mongo_connection()


if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(
        description="Remove parser-internal fields from stored resumes."
    )
    argument_parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply the removal. Without this flag, only report matching documents.",
    )
    arguments = argument_parser.parse_args()
    asyncio.run(migrate_experience_fields(apply=arguments.apply))
