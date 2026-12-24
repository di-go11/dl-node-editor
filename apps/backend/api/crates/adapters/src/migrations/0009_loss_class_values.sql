-- テーブル生成後このファイルは編集不可. テーブルの整合性が保てなくなるため。
-- 損失のクラスごとの値(docs/issues/2026-12-23/損失のクラスごとの重みと除外.md)。
-- loss_type ごとに意味が変わる JSON の配列(添字 = クラス ID):
--   cross_entropy … class_weights(クラスごとの重み)
--   focal         … class_alpha(クラスごとの α)
--   dice / combo  … excluded_classes(平均から外すクラス ID の一覧。添字ではなく値がクラス ID)
-- 使わない(空の)ときと、0009 より前の行は NULL。
ALTER TABLE training_config ADD COLUMN loss_class_values TEXT;
