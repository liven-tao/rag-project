"""对话记忆：用 MySQL 存历史对话，让大模型能接着上文回答。"""
import pymysql

from app.config import cfg

MAX_HISTORY = 50  # 只保留最近 50 条对话记录


def _get_mysql():
    """获取 MySQL 连接，每次操作新建，用完即关。"""
    return pymysql.connect(
        host=cfg.mysql_host,
        port=cfg.mysql_port,
        user=cfg.mysql_user,
        password=cfg.mysql_password,
        database=cfg.mysql_db,
        charset="utf8mb4",
        autocommit=True,
    )


def init_mysql():
    """建库 + 建表，服务启动时自动执行。连不上只警告，不影响服务启动。"""
    try:
        # 先连 MySQL 不指定库，创建数据库
        conn = pymysql.connect(
            host=cfg.mysql_host, port=cfg.mysql_port,
            user=cfg.mysql_user, password=cfg.mysql_password,
            charset="utf8mb4",
        )
        cursor = conn.cursor()
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{cfg.mysql_db}` CHARACTER SET utf8mb4")
        conn.commit()
        cursor.close()
        conn.close()

        # 再连到目标库，建表
        conn = _get_mysql()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id INT AUTO_INCREMENT PRIMARY KEY,
                role VARCHAR(10) NOT NULL COMMENT 'user 或 assistant',
                content TEXT NOT NULL COMMENT '消息内容',
                source VARCHAR(256) DEFAULT '' COMMENT '来源文件名',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """)
        conn.commit()
        cursor.close()
        conn.close()
        print(f"[OK] MySQL 对话记忆表初始化成功（数据库: {cfg.mysql_db}）")
    except Exception as e:
        print(f"[WARN] MySQL 初始化跳过（不影响服务启动）: {e}")


def save_message(role: str, content: str, source: str = ""):
    """保存一条对话记录，并把超过 MAX_HISTORY 条的旧记录删掉。

    MySQL 没启动时只打警告：记不上历史，但问答本身不受影响。
    """
    try:
        conn = _get_mysql()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO chat_history (role, content, source) VALUES (%s, %s, %s)",
            (role, content, source),
        )
        cursor.execute(
            "DELETE FROM chat_history WHERE id NOT IN ("
            "SELECT id FROM (SELECT id FROM chat_history ORDER BY id DESC LIMIT %s) AS t)",
            (MAX_HISTORY,),
        )
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"[WARN] 对话记忆未保存（MySQL 不可用）: {e}")


def get_history(limit: int = MAX_HISTORY) -> list[dict]:
    """取最近 limit 条对话记录，按时间正序返回（旧的在前）。"""
    conn = _get_mysql()
    cursor = conn.cursor(pymysql.cursors.DictCursor)
    cursor.execute(
        "SELECT role, content, source FROM chat_history ORDER BY id DESC LIMIT %s",
        (limit,),
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return list(reversed(rows))


def clear_history():
    """清空所有对话记录。"""
    conn = _get_mysql()
    cursor = conn.cursor()
    cursor.execute("TRUNCATE TABLE chat_history")
    cursor.close()
    conn.close()


def format_history() -> str:
    """把对话历史格式化成文本，拼进 prompt。"""
    try:
        history = get_history()
    except Exception:
        return "无"  # MySQL 没启动时，退化成没有历史
    if not history:
        return "无"
    lines = []
    for msg in history:
        role = "用户" if msg["role"] == "user" else "助手"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)
