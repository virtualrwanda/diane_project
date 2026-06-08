async function processFrames(videoElement, canvasElement, gateType) {
    const canvas = canvasElement;
    const ctx = canvas.getContext('2d');
    canvas.width = FRAME_WIDTH;
    canvas.height = FRAME_HEIGHT;
    let lastPlate = null;
    let lastPlateTime = 0;

    async function processFrame() {
        if ((gateType === 'entrance' && !isStreamingEntrance) || (gateType === 'exit' && !isStreamingExit)) {
            setTimeout(processFrame, 10);
            return;
        }

        ctx.drawImage(videoElement, 0, 0, FRAME_WIDTH, FRAME_HEIGHT);
        if (gateType === 'entrance') {
            frameCountEntrance++;
        } else {
            frameCountExit++;
        }

        if ((gateType === 'entrance' ? frameCountEntrance : frameCountExit) % FRAME_SKIP === 0) {
            const now = Date.now() / 1000;
            if (lastPlate && (now - lastPlateTime) < 5) {
                ctx.strokeStyle = 'green';
                ctx.lineWidth = 2;
                ctx.strokeRect(
                    FRAME_WIDTH * ROI_LEFT,
                    FRAME_HEIGHT * ROI_TOP,
                    FRAME_WIDTH * (ROI_RIGHT - ROI_LEFT),
                    FRAME_HEIGHT * (ROI_BOTTOM - ROI_TOP)
                );
                ctx.fillStyle = 'green';
                ctx.font = '20px monospace';
                ctx.fillText(lastPlate, 5, 50);
            } else {
                // Client-side OCR with Tesseract.js
                const roiCanvas = document.createElement('canvas');
                roiCanvas.width = FRAME_WIDTH * (ROI_RIGHT - ROI_LEFT);
                roiCanvas.height = FRAME_HEIGHT * (ROI_BOTTOM - ROI_TOP);
                const roiCtx = roiCanvas.getContext('2d');
                roiCtx.drawImage(
                    canvas,
                    FRAME_WIDTH * ROI_LEFT,
                    FRAME_HEIGHT * ROI_TOP,
                    FRAME_WIDTH * (ROI_RIGHT - ROI_LEFT),
                    FRAME_HEIGHT * (ROI_BOTTOM - ROI_TOP),
                    0, 0,
                    roiCanvas.width,
                    roiCanvas.height
                );
                const { data } = await Tesseract.recognize(
                    roiCanvas,
                    'eng',
                    {
                        tessedit_char_whitelist: 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
                        psm: 7
                    }
                );
                const text = data.text.replace(/[^A-Z0-9]/g, '').toUpperCase();
                if (text.length >= 5 && text.length <= 10 && PLATE_REGEX.test(text)) {
                    lastPlate = text;
                    lastPlateTime = now;
                    ctx.strokeStyle = 'green';
                    ctx.lineWidth = 2;
                    ctx.strokeRect(
                        FRAME_WIDTH * ROI_LEFT,
                        FRAME_HEIGHT * ROI_TOP,
                        FRAME_WIDTH * (ROI_RIGHT - ROI_LEFT),
                        FRAME_HEIGHT * (ROI_BOTTOM - ROI_TOP)
                    );
                    ctx.fillStyle = 'green';
                    ctx.font = '20px monospace';
                    ctx.fillText(text, 5, 50);
                    // Send plate to server for logging
                    if (ws && ws.readyState === WebSocket.OPEN) {
                        ws.send(JSON.stringify({ type: 'plate', gateType, plate_text: text }));
                    }
                }
            }
        }

        ctx.fillStyle = 'yellow';
        ctx.font = '20px monospace';
        ctx.fillText(`${gateType.charAt(0).toUpperCase() + gateType.slice(1)} Camera`, 5, 30);
        setTimeout(processFrame, 10);
    }

    processFrame();
}
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            async with aiosqlite.connect(settings.DB_PATH) as conn:
                with alerts_lock:
                    await websocket.send_json({"type": "alerts", "alerts": alerts[-100:]})
                disk = psutil.disk_usage(settings.RECORDINGS_DIR)
                await websocket.send_json({
                    "type": "status",
                    "is_recording_entrance": is_recording_entrance,
                    "is_recording_exit": is_recording_exit,
                    "storage_left": round(disk.free / (1024 * 1024), 1)
                })
                cursor = await conn.execute("SELECT COUNT(*) FROM plates WHERE exit_time IS NULL")
                current_vehicles = (await cursor.fetchone())[0]
                total_slots = settings.TOTAL_PARKING_SLOTS
                is_full = current_vehicles >= total_slots or all(slot_status.values())
                await websocket.send_json({
                    "type": "parking_status",
                    "current_vehicles": current_vehicles,
                    "total_slots": total_slots,
                    "is_full": is_full,
                    "status": "Full" if is_full else "Not Full",
                    "slot_status": slot_status
                })
                try:
                    data = await asyncio.wait_for(websocket.receive_json(), timeout=1.0)
                    if data.get("type") == "filter_plates":
                        query = "SELECT plate_text, entry_time, exit_time, duration_minutes, cost_rwf, video_path, slot, gate_type FROM plates WHERE 1=1"
                        params = []
                        if data.get("since"):
                            try:
                                dt_object = datetime.fromisoformat(data["since"])
                                query += " AND entry_time >= ?"
                                params.append(dt_object.strftime("%Y-%m-%d %H:%M:%S"))
                            except ValueError:
                                logger.warning(f"Invalid 'since' timestamp: {data['since']}")
                        query += " ORDER BY entry_time DESC LIMIT 50"
                        cursor = await conn.execute(query, params)
                        plates = [
                            {
                                "plate_text": row[0],
                                "entry_time": row[1],
                                "exit_time": row[2],
                                "duration_minutes": row[3],
                                "cost_rwf": row[4],
                                "video_path": row[5],
                                "slot": row[6],
                                "gate_type": row[7]
                            } for row in await cursor.fetchall()
                        ]
                        await websocket.send_json({"type": "plates", "plates": plates})
                    elif data.get("type") == "plate":
                        plate_text = data["plate_text"]
                        gate_type = data["gateType"]
                        current_time = datetime.now()
                        video_fn = start_recording(gate_type)
                        await log_entry_exit(plate_text, current_time, video_fn, gate_type)
                except asyncio.TimeoutError:
                    pass
            await asyncio.sleep(1)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        await websocket.close()