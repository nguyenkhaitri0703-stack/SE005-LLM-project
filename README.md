# waste-classifier

# SE005-LLM-project
SE005 LLM project

BÁO CÁO CHUNG:
1. Đặt vấn đề

Phân loại rác ngay từ đầu là bước quan trọng để việc tái chế hiệu quả. Tuy nhiên, nhiều người không chắc một món đồ cụ thể thuộc loại nào nên bỏ nhầm thùng, hoặc bỏ chung tất cả vào một chỗ. Rác bị lẫn làm việc tái chế khó hơn và tốn công xử lý ở các khâu sau.

Tra cứu bằng chữ cũng không tiện, vì người dùng phải biết tên và chất liệu của món đồ, trong khi chỉ cần nhìn là phân biệt được. Từ đó, nhóm đề xuất một ứng dụng web: người dùng chụp ảnh một món đồ, hệ thống dùng mô hình AI nhận diện ảnh và cho biết món đồ đó thuộc nhóm giấy, nhựa hay kim loại.

2. Người dùng mục tiêu

Người dân và hộ gia đình muốn bỏ rác đúng thùng nhưng chưa chắc về loại rác.
Sinh viên, học sinh (ký túc xá, trường học) cần một cách tra cứu nhanh, dễ dùng.
Người mới bắt đầu tập phân loại rác và muốn có hướng dẫn trực quan.

3. Yêu cầu và Input/Output

Yêu cầu chức năng: tải lên hoặc chụp một ảnh chứa một món đồ; phân loại món đồ vào đúng một trong ba nhóm; hiển thị kết quả cho người dùng.
Yêu cầu phi chức năng: giao diện đơn giản, dễ dùng; chạy cục bộ bằng Docker; thời gian phản hồi đủ nhanh.
Input: một ảnh (jpg, png hoặc webp) chứa một món đồ.
Output: một nhãn duy nhất, là paper, plastic hoặc metal.
Phạm vi: hệ thống chỉ phân biệt 3 nhóm trên. Ảnh có nhiều món đồ, hoặc rác thuộc nhóm khác (thủy tinh, rác hữu cơ), nằm ngoài phạm vi.

![CI](https://github.com/nguyenkhaitri0703-stack/SE005-LLM-project/actions/workflows/ci.yml/badge.svg)
