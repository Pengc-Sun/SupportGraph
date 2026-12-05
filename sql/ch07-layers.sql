SET NAMES utf8mb4;
ALTER TABLE conversations ADD COLUMN layer1_from_msg_id BIGINT NULL;
CREATE TABLE conversation_summaries (
  id BIGINT AUTO_INCREMENT PRIMARY KEY,
  conversation_id BIGINT NOT NULL,
  seq INT NOT NULL,
  from_msg_id BIGINT NOT NULL,
  upto_msg_id BIGINT NOT NULL,
  content TEXT NOT NULL,
  created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE KEY uq_conversation_seq (conversation_id,seq),
  FOREIGN KEY (conversation_id) REFERENCES conversations(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
