"""ДЗ 2, задача 1. Функции потерь для двухбашенных моделей.

Реализуйте все функции ниже и отправьте этот файл на AllCups.

Общие правила:
* релевантность пользователя u и айтема i — скалярное произведение r(u, i) = <u, i>;
* каждая функция возвращает скаляр (тензор размерности 0) — среднее по пользователям батча;
* лосс должен быть дифференцируем по всем вещественным входам (не вызывайте .detach(), .item(),
  .numpy() на промежуточных значениях — кроме места, где это явно требуется формулой);
* решение должно быть численно устойчивым: на тестах встречаются логиты порядка сотен.
  Используйте torch.logsumexp, F.logsigmoid, F.cross_entropy вместо ручного exp/log;
* можно использовать только torch (и стандартную библиотеку Python).
* у четырёх sampled/in-batch лоссов есть необязательный negative_mask (bool, True — допустимый негатив) для обучения
  в задачах 2–3; проверка этой задачи его не передаёт, при None считайте формулу без изменений. Его форма:
  - sampled_softmax_uniform_loss: [B, K] — можно ли брать негатив k для пользователя u;
  - три in-batch лосса: [B, B] — можно ли брать позитив строки v негативом для пользователя u
    (диагональ не используется: свой позитив негативом не бывает).

Обозначения размерностей: B — размер батча, d — размерность эмбеддингов,
N — размер каталога, K — число негативов.
"""
from typing import Optional

import torch
import torch.nn.functional as F


def full_softmax_loss(user_emb: torch.Tensor, item_emb: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
    """Full softmax по всему каталогу.

    user_emb: [B, d], item_emb: [N, d] — эмбеддинги всех айтемов каталога, pos_ids: [B] — индекс позитива.

    L = mean_u [ -r(u, i+) + log sum_{j in I} exp r(u, j) ]
    """
    raise NotImplementedError


def bce_loss(user_emb: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy: позитив против K негативов пользователя.

    user_emb: [B, d], pos_emb: [B, d], neg_emb: [B, K, d] — свои K негативов у каждого пользователя.

    L = mean_u [ -log sigma(r(u, i+)) - sum_{k=1..K} log(1 - sigma(r(u, i_k-))) ]
    (по негативам — сумма, по пользователям — среднее)
    """
    raise NotImplementedError


def bpr_loss(user_emb: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor) -> torch.Tensor:
    """Bayesian Personalized Ranking: каждая пара (позитив, негатив) пользователя.

    user_emb: [B, d], pos_emb: [B, d], neg_emb: [B, K, d].

    L = mean_u mean_k [ -log sigma(r(u, i+) - r(u, i_k-)) ]
    """
    raise NotImplementedError


def sampled_softmax_uniform_loss(user_emb: torch.Tensor, pos_emb: torch.Tensor, pos_ids: torch.Tensor,
                                 neg_emb: torch.Tensor, neg_ids: torch.Tensor,
                                 negative_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Sampled softmax с общими для всего батча негативами, просемплированными равномерно из каталога.

    user_emb: [B, d], pos_emb: [B, d], pos_ids: [B], neg_emb: [K, d], neg_ids: [K].

    L = mean_u [ -r(u, i+) + log( exp r(u, i+) + sum_{k: neg_ids[k] != pos_ids[u]} exp r(u, i_k-) ) ]

    Важно: негатив, совпавший с позитивом пользователя (accidental hit), из знаменателя исключается.
    """
    raise NotImplementedError


def in_batch_softmax_loss(user_emb: torch.Tensor, pos_emb: torch.Tensor, pos_ids: torch.Tensor,
                          negative_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Sampled softmax с in-batch негативами: негативы пользователя u — позитивы остальных пользователей батча.

    user_emb: [B, d], pos_emb: [B, d] (строка b — эмбеддинг позитива пользователя b), pos_ids: [B].

    L = mean_u [ -r(u, p_u) + log( exp r(u, p_u) + sum_{v != u, pos_ids[v] != pos_ids[u]} exp r(u, p_v) ) ]

    Важно: если в батче встречается тот же айтем, что и позитив пользователя u (в другой строке),
    он не считается негативом для u.
    """
    raise NotImplementedError


def in_batch_logq_loss(user_emb: torch.Tensor, pos_emb: torch.Tensor, pos_ids: torch.Tensor,
                       log_q: torch.Tensor, negative_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """In-batch sampled softmax со стандартной logQ-коррекцией (Yi et al., 2019).

    log_q: [B] — log q(p_v), логарифм вероятности айтема p_v попасть в батч
    (доля айтема среди всех обучающих взаимодействий).

    Скорректированный логит: s(u, v) = r(u, p_v) - log q(p_v) — для ВСЕХ столбцов, включая позитив.
    L = mean_u [ -s(u, u) + log( exp s(u, u) + sum_{v != u, pos_ids[v] != pos_ids[u]} exp s(u, v) ) ]
    """
    raise NotImplementedError


def corrected_logq_loss(user_emb: torch.Tensor, pos_emb: torch.Tensor, pos_ids: torch.Tensor,
                        log_q: torch.Tensor, negative_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """In-batch sampled softmax с исправленной logQ-коррекцией.

    Khrylchenko et al. Correcting the LogQ Correction: Revisiting Sampled Softmax for Large-Scale Retrieval.
    RecSys 2025. https://arxiv.org/abs/2507.09331

    Негативы пользователя u: N(u) = {v : pos_ids[v] != pos_ids[u]}, n_u = |N(u)|.
    Позитив в знаменатель НЕ входит, логиты негативов корректируются на -log q:

        lse_u   = log sum_{v in N(u)} exp( r(u, p_v) - log q(p_v) )
        loss_u  = lse_u - r(u, p_u)
        P_u     = exp r(u, p_u) / ( exp r(u, p_u) + exp(lse_u) / n_u )
        w_u     = stop_gradient(1 - P_u)

        L = mean_{u: n_u > 0} [ w_u * loss_u ]

    Пользователи без негативов (n_u = 0) в среднее не входят.
    """
    raise NotImplementedError
