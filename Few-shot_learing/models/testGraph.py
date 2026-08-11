# test_graph_structure.py
import torch
import numpy as np


# 模拟LDMPG-Net的图结构构建
def test_graph_structure():
    # 模拟参数
    batch_size = 32
    enc_in = 7
    patch_num = 24  # 示例
    fix_prompt_len = 8
    task_prompt_len = 8
    split_len = 2

    # 构建序列
    def construct_sequence(patch_num, fix_len, split_len, task_len):
        interval = patch_num // split_len
        result = np.array([])
        idx = 1

        for i in range(split_len):
            begin = i * interval
            end = patch_num if i == (split_len - 1) else (i + 1) * interval

            # 添加当前段的块
            result = np.concatenate((result, np.ones(end - begin) * idx))
            idx += 1

            # 如果不是最后一段，添加固定提示词
            if i == (split_len - 1):
                pass
            else:
                result = np.concatenate((result, np.ones(fix_len) * idx))
                idx += 1

        # 添加任务提示词
        result = np.concatenate((result, np.ones(task_len) * idx))
        return result

    sequence = construct_sequence(patch_num, fix_prompt_len, split_len, task_prompt_len)
    print(f"序列长度: {len(sequence)}")
    print(f"序列内容: {sequence}")

    # 构建边
    def build_edges(array):
        even_values = [x for x in set(array) if x % 2 == 0]
        odd_values = [x for x in set(array) if x % 2 != 0]

        even_last_indices = {x: np.max(np.where(array == x)[0]) for x in even_values}
        even_first_indices = {x: np.min(np.where(array == x)[0]) for x in even_values}
        odd_indices = {x: np.where(array == x)[0] for x in odd_values}

        edges = []
        edge_mask = []
        mask_counter = 0

        for even in sorted(even_values):
            for odd in odd_values:
                if odd < even:
                    for odd_idx in odd_indices[odd]:
                        edges.append((odd_idx, even_first_indices[even]))
                        edge_mask.append(mask_counter)
            mask_counter += 1

            if even < max(even_values):
                next_odd = even + 1
                if next_odd in odd_indices:
                    for next_odd_idx in odd_indices[next_odd]:
                        edges.append((even_last_indices[even], next_odd_idx))
                        edge_mask.append(mask_counter)
            mask_counter += 1

        edges = np.array(edges, dtype=np.int64)
        return edges, edge_mask

    edges, edge_mask = build_edges(sequence)
    print(f"边数量: {len(edges)}")
    print(f"边示例: {edges[:5]}")

    # 扩展边
    def expand_edges(edge_all, B, N):
        E = edge_all.shape[1]
        expanded_edges = edge_all.unsqueeze(0).repeat(B, 1, 1)
        offsets = torch.arange(B) * N
        offsets = offsets.view(B, 1, 1)
        expanded_edges = torch.tensor(expanded_edges) + offsets
        expanded_edges = expanded_edges.permute(1, 0, 2).contiguous().view(2, -1)
        return expanded_edges

    total_nodes = len(sequence)
    expanded_edges = expand_edges(torch.tensor(edges).t().contiguous(), batch_size * enc_in, total_nodes)

    print(f"扩展后边索引形状: {expanded_edges.shape}")
    print(f"最大索引: {expanded_edges.max().item()}")
    print(f"期望最大索引: {(batch_size * enc_in * total_nodes) - 1}")

    # 检查是否越界
    if expanded_edges.max().item() >= batch_size * enc_in * total_nodes:
        print("错误: 索引越界!")
    else:
        print("图结构构建正常")


if __name__ == "__main__":
    test_graph_structure()
