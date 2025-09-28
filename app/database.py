import pandas as pd
import os

# Xác định đường dẫn tuyệt đối tới thư mục data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

BOOKS_FILE = os.path.join(DATA_DIR, "books.csv")
ORDERS_FILE = os.path.join(DATA_DIR, "orders.csv")


# ----- BOOKS -----
def list_books():
    """Hiển thị toàn bộ sách trong kho"""
    return pd.read_csv(BOOKS_FILE)


def get_book_info(title):
    """Tìm thông tin sách theo tiêu đề (title)"""
    df = pd.read_csv(BOOKS_FILE)
    book = df[df["title"].str.lower() == title.lower()]
    return book if not book.empty else None


# ----- ORDERS -----
def list_orders():
    """Hiển thị toàn bộ đơn hàng"""
    return pd.read_csv(ORDERS_FILE)


def create_order(customer_name, phone, address, book_id, quantity, status="Pending"):
    """Thêm đơn hàng mới vào orders.csv"""
    df_orders = pd.read_csv(ORDERS_FILE)

    # Tạo order_id mới
    new_id = df_orders["order_id"].max() + 1 if not df_orders.empty else 1

    new_order = {
        "order_id": new_id,
        "customer_name": customer_name,
        "phone": phone,
        "address": address,
        "book_id": book_id,
        "quantity": quantity,
        "status": status,
    }

    # Ghi vào DataFrame
    df_orders = pd.concat([df_orders, pd.DataFrame([new_order])], ignore_index=True)
    df_orders.to_csv(ORDERS_FILE, index=False)

    return new_order


def update_stock(book_id, quantity):
    """Giảm số lượng tồn kho khi đặt hàng"""
    df_books = pd.read_csv(BOOKS_FILE)
    if book_id not in df_books["book_id"].values:
        return f"❌ Không tìm thấy book_id {book_id}"

    stock = df_books.loc[df_books["book_id"] == book_id, "stock"].values[0]
    if stock < quantity:
        return f"⚠️ Chỉ còn {stock} quyển trong kho"

    # Giảm số lượng
    df_books.loc[df_books["book_id"] == book_id, "stock"] = stock - quantity
    df_books.to_csv(BOOKS_FILE, index=False)
    return f"✅ Đặt thành công. Còn lại {stock - quantity} quyển trong kho."




