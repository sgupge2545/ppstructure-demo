from paddleocr import PPStructureV3
import cv2
import json

# PPStructureV3を初期化（KIE機能付き）
kie_pipeline = PPStructureV3(
    lang="japan",
    kie=True,
)

# 処理する画像ファイルのパス
image_path = "invoice.jpg"

# 画像を読み込み
image = cv2.imread(image_path)
if image is None:
    print(f"画像ファイル {image_path} が見つかりません")
    exit(1)

# KIEを実行
result = kie_pipeline.predict(image_path)

print(f"結果の型: {type(result)}")
print(f"結果の長さ: {len(result) if hasattr(result, '__len__') else '不明'}")

# KIE検出結果を処理
if result is not None and len(result) > 0:
    print("\n=== KIE検出結果 ===")

    for i, item in enumerate(result):
        print(f"\n--- 項目 {i + 1} ---")

        # KIE結果からキー情報を抽出
        if "kie_res" in item:
            kie_res = item["kie_res"]
            print("=== キー情報抽出結果 ===")
            for key_info in kie_res:
                if "key" in key_info and "value" in key_info:
                    key = key_info["key"]
                    value = key_info["value"]
                    confidence = key_info.get("confidence", "N/A")
                    print(f"キー: {key}")
                    print(f"値: {value}")
                    print(f"信頼度: {confidence}")
                    print("-" * 30)

        # テーブル認識結果からHTMLを抽出
        if "table_res_list" in item:
            table_list = item["table_res_list"]
            for j, table_item in enumerate(table_list):
                if "pred_html" in table_item:
                    html_content = table_item["pred_html"]

                    # HTMLファイルに保存
                    filename = f"table_{i + 1}_{j + 1}.html"
                    with open(filename, "w", encoding="utf-8") as f:
                        f.write(html_content)
                    print(f"HTMLテーブルを {filename} に保存しました")

                    # HTMLの内容を表示
                    print(f"HTMLコンテンツ（最初の500文字）:")
                    print(
                        html_content[:500] + "..."
                        if len(html_content) > 500
                        else html_content
                    )

        # すべてのキーとバリューをJSON形式で出力
        print("すべての結果:")
        print(json.dumps(item, indent=2, ensure_ascii=False, default=str))

        print("-" * 50)
else:
    print("情報が検出されませんでした")
