from app.tools.builtin.orders import query_order, query_product

async def test_query_order_deterministic_and_shaped():
    r1 = await query_order.ainvoke({"order_id": "1001"})
    r2 = await query_order.ainvoke({"order_id": "1001"})
    assert r1 == r2                                  # 同种子可复现
    assert r1["order_id"] == "1001"
    assert r1["status"] in {"待付款", "已付款", "已发货", "已签收"}

async def test_query_product_name():
    assert query_product.name == "query_product"
    p = await query_product.ainvoke({"product_name": "猫粮"})
    assert p["product_name"] == "猫粮" and "price" in p

# ---- ch05 D7:工具间真实数据依赖(query_order → tracking_no → query_logistics)----

async def test_query_order_returns_deterministic_tracking_no():
    r1 = await query_order.ainvoke({"order_id": "1001"})
    r2 = await query_order.ainvoke({"order_id": "1001"})
    assert isinstance(r1["tracking_no"], str)
    assert r1["tracking_no"].startswith("SF")
    assert r1["tracking_no"] == r2["tracking_no"]        # 同订单号可复现

async def test_query_order_1001_shipped_for_demo():
    # Ruling 18:验收演示「订单1001的物流到哪了」要求 1001 已发货,才能顺序走 query_logistics
    r = await query_order.ainvoke({"order_id": "1001"})
    assert r["status"] == "已发货"
    assert isinstance(r["tracking_no"], str) and r["tracking_no"].startswith("SF")
    r2 = await query_order.ainvoke({"order_id": "1001"})
    assert r == r2                                       # 仍确定性可复现
