-- Runs once, on the first start with an empty data volume.
-- A separate database for the integration tests (TEST_DATABASE_URL): they drop and empty
-- its tables, so they must never run against the database of the app. The tests create the
-- vector extension and the tables themselves, through the app's migrations.
CREATE DATABASE rag_test;
