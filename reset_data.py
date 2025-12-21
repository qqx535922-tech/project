import os
import shutil
import config
import utils


def clean_directory(folder_path):
    """清空一个文件夹下的所有文件，但保留文件夹本身"""
    if not os.path.exists(folder_path):
        print(f"⚠️ Directory not found: {folder_path}")
        return

    print(f"Cleaning: {folder_path} ...")

    # 遍历文件夹下的所有内容
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        try:
            # 如果是文件或软链接，直接删除
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            # 如果是子文件夹，递归删除
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print(f"Failed to delete {file_path}. Reason: {e}")

    print("   ✅ Done.")


def run():
    print("--- 🗑️ Data Reset Tool ---")

    # 1. 询问确认 (防止手滑误删)
    confirm = input("Are you sure you want to delete ALL processed and matched data? (y/n): ")
    if confirm.lower() != 'y':
        print("Operation cancelled.")
        return

    # 2. 清空 Processed 目录
    clean_directory(config.PROCESSED_DATA_DIR)

    # 3. 清空 Matched 目录
    # 注意：Matched 目录可能在 config 中没定义常量，直接拼接
    matched_dir = os.path.join(config.ROOT_DIR, "data", "matched")
    clean_directory(matched_dir)

    print("\n✨ All intermediate data cleaned. You can now re-run 1_preprocess.py.")


if __name__ == "__main__":
    run()