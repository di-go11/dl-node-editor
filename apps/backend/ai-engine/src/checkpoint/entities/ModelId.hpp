#pragma once

#include <cctype>
#include <string>

// model_id の形の規則。model_id は checkpoint のファイル名(<model_id>_best.pt など)に使うため、
// 保存先の外に書き込んだり、外のファイルを消したりできないよう、英数字・'-'・'_' だけを許す
// (Rust が送る UUID はこの範囲に収まる)。学習(TrainingProtoMapper)と削除(CheckpointServiceImpl)が使う。
//
// ヘッダだけで完結させている(inline)。ai_engine_grpc は ai_engine_lib にリンクしないため、
// .cpp に置くと、ai_engine_grpc だけをリンクするテスト(training_proto_mapper_test)でリンクできなくなる。

// 空でなく、英数字・'-'・'_' だけからなるなら true
inline bool isValidModelId(const std::string &modelId)
{
    if (modelId.empty())
    {
        return false;
    }
    for (const char c : modelId)
    {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_'))
        {
            return false;
        }
    }
    return true;
}
