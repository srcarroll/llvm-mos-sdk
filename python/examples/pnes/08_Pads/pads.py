from pmos import pnes, PMOSFunc

yellow_sprite = pnes.ppu.global_meta_sprite(
    "yellow_sprite",
    [
        [pnes.ppu.SpriteData(tile=0), pnes.ppu.SpriteData(tile=0, flip_hz=True)],
        [pnes.ppu.SpriteData(tile=16), pnes.ppu.SpriteData(tile=16, flip_hz=True)],
    ],
)

blue_sprite = pnes.ppu.global_meta_sprite(
    "blue_sprite",
    [
        [
            pnes.ppu.SpriteData(tile=0, palette_id=1),
            pnes.ppu.SpriteData(tile=0, flip_hz=True, palette_id=1),
        ],
        [
            pnes.ppu.SpriteData(tile=16, palette_id=1),
            pnes.ppu.SpriteData(tile=16, flip_hz=True, palette_id=1),
        ],
    ],
)


class BoxGuy(pnes.BasicStructClass):
    x: int
    y: int
    width: int
    height: int


box_guy_1 = BoxGuy(20, 20, 15, 15, name="box_guy_1")

box_guy_2 = BoxGuy(70, 20, 15, 15, name="box_guy_2")


@PMOSFunc
def movement():
    pad0 = pnes.pad.read(0)
    pad1 = pnes.pad.read(1)

    one = pnes.create_int(1, 8)

    # check pad0 and move box_guy_1
    if_right_op = pnes.IfOp(pnes.pad.check_button(pad0, "right"))
    with if_right_op.then_block:
        box_guy_1.x = pnes.add(one, box_guy_1.x)
    with if_right_op.else_block:
        if_left_op = pnes.IfOp(pnes.pad.check_button(pad0, "left"))
        with if_left_op.then_block:
            box_guy_1.x = pnes.sub(box_guy_1.x, one)
        with if_left_op.else_block:
            pass

    if_down_op = pnes.IfOp(pnes.pad.check_button(pad0, "down"))
    with if_down_op.then_block:
        box_guy_1.y = pnes.add(one, box_guy_1.y)
    with if_down_op.else_block:
        if_up_op = pnes.IfOp(pnes.pad.check_button(pad0, "up"))
        with if_up_op.then_block:
            box_guy_1.y = pnes.sub(box_guy_1.y, one)
        with if_up_op.else_block:
            pass

    # check pad1 and move box_guy_2
    if_right_op = pnes.IfOp(pnes.pad.check_button(pad1, "right"))
    with if_right_op.then_block:
        box_guy_2.x = pnes.add(one, box_guy_2.x)
    with if_right_op.else_block:
        if_left_op = pnes.IfOp(pnes.pad.check_button(pad1, "left"))
        with if_left_op.then_block:
            box_guy_2.x = pnes.sub(box_guy_2.x, one)
        with if_left_op.else_block:
            pass

    if_down_op = pnes.IfOp(pnes.pad.check_button(pad1, "down"))
    with if_down_op.then_block:
        box_guy_2.y = pnes.add(one, box_guy_2.y)
    with if_down_op.else_block:
        if_up_op = pnes.IfOp(pnes.pad.check_button(pad1, "up"))
        with if_up_op.then_block:
            box_guy_2.y = pnes.sub(box_guy_2.y, one)
        with if_up_op.else_block:
            pass


@PMOSFunc
def draw_sprites():
    pnes.ppu.oam_clear()
    pnes.ppu.set_meta_sprite_at(
        pnes.ppu.get_global_meta_sprite(blue_sprite), box_guy_1.x, box_guy_1.y
    )
    pnes.ppu.set_meta_sprite_at(
        pnes.ppu.get_global_meta_sprite(yellow_sprite), box_guy_2.x, box_guy_2.y
    )


@PMOSFunc
def main():
    pnes.ppu.ppu_off()

    pnes.ppu.set_background_palette(
        15,
        # greys
        [0, 16, 48],
        # blues
        [1, 33, 49],
        # reds
        [6, 38, 54],
        # greens
        [9, 41, 57],
    )

    pnes.ppu.set_sprite_palette(
        15,
        # black, black yellow
        [15, 15, 40],
        # blues
        [1, 33, 49],
        # reds
        [6, 38, 54],
        # greens
        [9, 41, 57],
    )

    pnes.ppu.bank_spr(1)

    # This can also be a global python var.
    # It makes no difference for the NES program since it is a compile-time constant
    text = "SpriteCollisions!"

    # This is a compile-time loop and therefore will be compiled as unrolled.
    # If you want it to compile as an actual loop, then `text` needs to be
    # an actual SSA `Value` and replace this loop with something like `pnes.InfinitLoop`.
    # But the functionality for that kind of loop does not exist in `pnes` yet.
    for i, t in enumerate(text):
        # `ord` gets the ascii value of a character,
        # which, by construction, is the index of the corresponding
        # tile index in `Alpha.chr`
        pnes.ppu.set_tile_at(ord(t), 7 + i, 14)

    pnes.ppu.ppu_on()

    with pnes.InfiniteLoopOp() as loop:
        pnes.ppu.wait_nmi()
        movement()
        draw_sprites()

    return pnes.create_index(0)
