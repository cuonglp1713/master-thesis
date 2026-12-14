# Credential cleanup — 14/12/2026

## Thay đổi hiện hành

- Bảy notebook lịch sử đã thay 19 chỗ ghi trực tiếp token Hugging Face bằng `os.environ['HF_TOKEN']`.
- Notebook review bổ sung `import os`; notebook training đã có import này.
- Không đổi logic training, dataset/model IDs, outputs hoặc kết quả thực nghiệm.
- README đầu repo bổ sung bản đồ script và cách cung cấp token qua environment.
- `tests/test_no_embedded_credentials.py` quét source/doc text của working tree và kiểm tra các auth cells dùng environment; thông báo lỗi chỉ nêu đường dẫn/loại, không in giá trị token.

## Việc chủ tài khoản cần làm

Thu hồi hoặc thay mọi token từng xuất hiện trong notebook đã commit, kể cả khi repository là private; không gửi token mới vào chat hoặc commit.
Credential cũ vẫn có thể đọc trong lịch sử Git: lượt này **không rewrite history**, không force-push và không tự thu hồi token hay thay credential GitHub.
Nếu cần loại token khỏi toàn bộ lịch sử, thực hiện thành một đầu việc riêng có phối hợp với người đang dùng các clone.

## Kiểm tra offline

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m unittest discover \
  -s tests -p 'test_no_embedded_credentials.py'
```

Đây là kiểm tra định dạng token phổ biến trong các file text, không phải bảo đảm phát hiện mọi dạng secret hoặc chứng nhận toàn bộ lịch sử Git đã sạch.
Không chạy notebook training, không gọi Hugging Face/OpenAI và không ghi lên Hub khi kiểm tra.

Kết quả local: **2 tests PASS**, 7 notebook JSON hợp lệ và đối chiếu với HEAD trước sửa xác nhận chỉ thay 19 token literals cùng một dòng `import os`; output/metadata và các source khác giữ nguyên.
Các link local trong README và `git diff --check` PASS; `.env` vẫn bị ignore.

Trạng thái đồng bộ: GitHub authentication trên máy đang lỗi credential helper; chưa xác nhận các thay đổi này đã được push, cần đăng nhập GitHub hợp lệ trước khi đồng bộ.
