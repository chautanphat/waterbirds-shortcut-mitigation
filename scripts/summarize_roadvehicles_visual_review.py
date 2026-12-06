"""Join explicit visual observations with the read-only image audit."""
import argparse
import html
import json
from pathlib import Path

import pandas as pd

from audit_roadvehicles_visual_quality import contact_sheets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    out = args.audit.resolve()
    summary = json.loads((out/"summary.json").read_text(encoding="utf-8"))
    findings = json.loads((out/"visual_findings.json").read_text(encoding="utf-8"))
    root = Path(summary["dataset_root"])
    audit = pd.read_csv(out/"image_audit.csv").fillna({"reasons": ""})
    sample = pd.read_csv(out/"random_review_sample.csv")
    flagged = pd.read_csv(out/"flagged_images.csv")
    lowest = audit[audit.status.isin(["readable", "review"])].nsmallest(48, "foreground_bbox_laplacian")
    affected = pd.read_csv(out/"affected_foreground_reuse.csv")
    reviewed_ids = set(pd.concat([sample, flagged, lowest, affected]).img_id)
    records = []
    for category, value in findings["categories"].items():
        for image_id in value["ids"]:
            assert image_id in reviewed_ids, f"Unreviewed image {image_id}"
            records.append(dict(img_id=image_id, category=category,
                                severity=value["severity"], visual_note=value["note"]))
    observed = pd.DataFrame(records)
    assert not observed.img_id.duplicated().any(), "Assign one primary category per image."
    details = audit.merge(observed, on="img_id", how="left")
    details["visually_reviewed"] = details.img_id.isin(reviewed_ids)
    details["reviewer"] = details.visually_reviewed.map({True:"assistant_vision",False:""})
    details.to_csv(out/"audit_with_visual_review.csv", index=False)
    defects = details[details.severity.notna()].copy()
    defects.to_csv(out/"visually_observed_defects.csv", index=False)
    critical = defects[defects.severity == "critical_subject"].copy()
    critical["reasons"] = critical.category
    contact_sheets(critical, root, out, "critical_subject", "Observed severe subject defects - assistant visual screening")
    counts = defects.groupby(["severity", "category"]).size().to_dict()
    visual_summary = dict(reviewed_images=len(reviewed_ids), observed_problem_images=len(defects),
                          critical_subject_images=len(critical),
                          other_major_composite_images=int((defects.severity == "major_composite").sum()),
                          critical_ids=critical.img_id.tolist(),
                          category_counts=observed.category.value_counts().to_dict(),
                          by_split=defects.groupby(["split","severity"]).size().unstack(fill_value=0).to_dict("index"),
                          random_sample_observed_issues=int(sample.img_id.isin(defects.img_id).sum()),
                          random_sample_critical_subjects=int(sample.img_id.isin(critical.img_id).sum()),
                          human_verified=False, inference="Lower bounds in available files; no population extrapolation.")
    (out/"visual_summary.json").write_text(json.dumps(visual_summary, indent=2), encoding="utf-8")
    lines = [
        "# Rà soát chất lượng RoadVehicles",
        "",
        "Đã quét các file đang có trong bản dataset dùng cho paper.",
        "",
        f"- Manifest chứa {summary['expected_rows']:,} ảnh.",
        f"- Đã đọc và kiểm tra pixel, kích thước, hash của {summary['scanned_files']:,} ảnh.",
        "- Có đủ 1.920 ảnh validation và 2.880 ảnh test. Thư mục train với 7.200 ảnh chưa có ở bản local này.",
        "- Không phát hiện file hỏng, ảnh gần như trống, sai kích thước, sai hash hoặc file trùng hash trong các ảnh đã quét.",
        "- 25 ảnh bị đánh dấu tự động, gồm 13 ảnh có hơn 60% pixel tối và 12 ảnh có cạnh ngắn khung foreground dưới 28 pixel.",
        "",
        "## Quan sát thị giác",
        "",
        f"Đã xem {len(reviewed_ids)} ảnh khác nhau, gồm mẫu ngẫu nhiên 128 ảnh từ đủ 32 nhóm ở cả val và test, ảnh bị gắn cờ, 48 ảnh có độ chi tiết foreground thấp nhất và ảnh dùng lại nguồn foreground lỗi.",
        f"Ghi nhận {len(critical)} ảnh có lỗi chủ thể nặng và {visual_summary['other_major_composite_images']} ảnh khác có lỗi ghép rõ rệt.",
        "",
        "- 9 ảnh có chủ thể sai hoặc gần như không thể nhận ra xe.",
        "- 5 ảnh có foreground xe đạp biến dạng nặng, chỉ còn nét hoặc mảng nhòe.",
        "- 5 ảnh mất phần lớn thân xe, chỉ còn dải nóc, thân hoặc khung gầm.",
        "- Các lỗi ghép khác gồm xe đè lên người hoặc động vật, xe lơ lửng, đặt trên nước hoặc kết cấu nhà, phối cảnh sai và foreground quá mờ.",
        "",
        "Các nhãn quan sát do trợ lý xem ảnh và còn cần người dùng xác nhận. 19 là số lỗi chủ thể nặng đã quan sát được. Việc quét pixel đủ 4.800 ảnh không xác nhận rằng những ảnh còn lại đều đạt chất lượng thị giác.",
        "Mẫu ngẫu nhiên được lấy hai ảnh cho mỗi tổ hợp split và group với seed 42. Tập ảnh xem thêm được ưu tiên theo rủi ro. Báo cáo không suy rộng tỷ lệ lỗi của mẫu này sang toàn bộ dataset.",
        "",
        "## File để kiểm tra",
        "",
        "- review.html hiển thị từng ảnh lỗi cùng ID, split, group và lý do.",
        "- critical_subject_01.jpg tổng hợp các ảnh có lỗi chủ thể nặng.",
        "- image_audit.csv chứa kết quả tự động cho đủ 12.000 dòng metadata.",
        "- visually_observed_defects.csv chứa các lỗi đã quan sát, mỗi ảnh có một nhóm lỗi chính.",
        "- audit_with_visual_review.csv kết hợp kết quả pixel và nhãn quan sát, đồng thời ghi rõ ảnh nào đã được xem.",
        "- visual_findings.json lưu những quyết định đánh giá để có thể đối chiếu lại.",
        "",
        f"Quét pixel và xuất bảng ảnh mất {summary['elapsed_seconds']} giây. Thời gian này chưa tính xem ảnh và lập báo cáo.",
        "",
        "## Tái lập",
        "",
        "Chạy từ thư mục POTER.",
        "",
        '    .venv/Scripts/python.exe scripts/audit_roadvehicles_visual_quality.py --dataset data/roadvehicles/data/final_dataset --output outputs/roadvehicles_visual_audit_20261129',
        '    .venv/Scripts/python.exe scripts/summarize_roadvehicles_visual_review.py --audit outputs/roadvehicles_visual_audit_20261129',
    ]
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    cards = []
    for row in defects.to_dict("records"):
        path = "../../data/roadvehicles/data/final_dataset/" + row["img_filename"]
        cards.append(
            f'<article data-severity="{row["severity"]}"><a href="{html.escape(path)}">'
            f'<img loading="lazy" src="{html.escape(path)}" alt="Image {row["img_id"]}"></a>'
            f'<b>ID {row["img_id"]} · group {row["group_id"]} · '
            f'{"val" if row["split"] == 1 else "test"}</b>'
            f'<p>{html.escape(row["category"])}</p><p>{html.escape(row["visual_note"])}</p></article>')
    page = """<!doctype html><html lang="vi"><meta charset="utf-8">
<title>Rà soát ảnh RoadVehicles</title><style>
body{font-family:Arial,sans-serif;margin:24px;background:#f2f3f5;color:#18202c}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(256px,1fr));gap:16px}
article{background:white;padding:12px;border-radius:8px}img{width:256px;height:256px;object-fit:contain;max-width:100%}
p{line-height:1.4}article p{font-size:13px}select{padding:8px;margin-bottom:20px}
</style><h1>Rà soát ảnh RoadVehicles</h1>"""
    page += (f"<p>Đã quét 4.800 file và xem {len(reviewed_ids)} ảnh. Ghi nhận {len(critical)} ảnh có lỗi chủ thể nặng "
             f"và {visual_summary['other_major_composite_images']} ảnh khác có lỗi ghép rõ rệt. Nhãn do trợ lý xem ảnh, chờ người dùng xác nhận.</p>"
             "<p>7.200 ảnh train chưa có tại bản local. Số liệu là các trường hợp đã quan sát.</p>"
             '<select aria-label="Lọc mức lỗi" onchange="document.querySelectorAll(\'article\').forEach(e=>e.hidden=this.value!==\'all\'&&e.dataset.severity!==this.value)">'
             '<option value="all">Tất cả lỗi đã quan sát</option><option value="critical_subject">Lỗi chủ thể nặng</option>'
             '<option value="major_composite">Lỗi ghép khác</option></select><main>'
             + "".join(cards) + "</main></html>")
    (out/"review.html").write_text(page, encoding="utf-8")
    print(json.dumps(visual_summary, indent=2))


if __name__ == "__main__":
    main()
