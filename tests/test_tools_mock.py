from app.tools.business import query_logistics, query_order, query_product

async def test_query_order_deterministic_and_shaped():
    r1 = await query_order.ainvoke({"order_id": "1001"})
    r2 = await query_order.ainvoke({"order_id": "1001"})
    assert r1 == r2                                  # 同种子可复现
    assert r1["order_id"] == "1001"
    assert r1["status"] in {"待付款", "已付款", "已发货", "已签收"}

async def test_query_product_and_logistics_names():
    assert query_product.name == "query_product"
    assert query_logistics.name == "query_logistics"
    p = await query_product.ainvoke({"product_name": "猫粮"})
    assert p["product_name"] == "猫粮" and "price" in p
    lg = await query_logistics.ainvoke({"tracking_no": "SF1234567890"})
    assert lg["tracking_no"] == "SF1234567890" and "status" in lg and "timeline" in lg

# ---- ch05 D7:工具间真实数据依赖(query_order → tracking_no → query_logistics)----

async def test_query_order_returns_deterministic_tracking_no():
    r1 = await query_order.ainvoke({"order_id": "1001"})
    r2 = await query_order.ainvoke({"order_id": "1001"})
    assert isinstance(r1["tracking_no"], str)
    assert r1["tracking_no"].startswith("SF")
    assert r1["tracking_no"] == r2["tracking_no"]        # 同订单号可复现

async def test_query_logistics_schema_takes_tracking_no_not_order_id():
    props = query_logistics.args_schema.model_json_schema()["properties"]
    assert "tracking_no" in props
    assert "order_id" not in props                       # 不再接受 order_id,逼出串行依赖

async def test_query_order_1001_shipped_for_demo():
    # Ruling 18:验收演示「订单1001的物流到哪了」要求 1001 已发货,才能顺序走 query_logistics
    r = await query_order.ainvoke({"order_id": "1001"})
    assert r["status"] == "已发货"
    assert isinstance(r["tracking_no"], str) and r["tracking_no"].startswith("SF")
    r2 = await query_order.ainvoke({"order_id": "1001"})
    assert r == r2                                       # 仍确定性可复现

async def test_query_logistics_by_tracking_no_deterministic_and_shaped():
    lg1 = await query_logistics.ainvoke({"tracking_no": "SF1234567890"})
    lg2 = await query_logistics.ainvoke({"tracking_no": "SF1234567890"})
    assert lg1 == lg2                                    # 同物流单号可复现
    assert lg1["tracking_no"] == "SF1234567890"
    assert "order_id" not in lg1
    assert "status" in lg1 and "location" in lg1 and "timeline" in lg1
