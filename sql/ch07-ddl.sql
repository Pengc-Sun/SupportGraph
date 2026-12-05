SET NAMES utf8mb4;
ALTER TABLE conversations ADD COLUMN summary TEXT NULL;
ALTER TABLE conversations ADD COLUMN summary_upto_msg_id BIGINT NULL;
