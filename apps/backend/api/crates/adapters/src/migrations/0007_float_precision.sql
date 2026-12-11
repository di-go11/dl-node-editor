-- テーブル生成後このファイルは編集不可. テーブルの整合性が保てなくなるため。
-- 順伝播の計算精度(混合精度(bf16)での学習 issue)。
-- 0007 より前の行は fp32 になる(当時は fp32 しかなかった)。
-- training_config は run ごとの行なので、再開で精度を変えても run ごとに残る。
ALTER TABLE training_config ADD COLUMN float_precision TEXT NOT NULL DEFAULT 'fp32'; -- fp32 / bf16
