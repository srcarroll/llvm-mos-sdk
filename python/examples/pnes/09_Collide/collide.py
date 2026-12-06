from pmos import pnes, PMOSFunc, i8, i16, structures, UnsignedValue
import mlir.extras.types as T
from mlir import ir
from mlir.dialects import llvm
from mlir.extras.dialects import scf

c1 = structures.PArray(
    240,
    T.i8(),
    "c1",
    # fmt: off
    inits = [
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,1,0,0,0,0,0,0,0,0,1,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
    ],
    # fmt: on
)

c2 = structures.PArray(
    240,
    T.i8(),
    "c2",
    # fmt: off
    inits = [
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,
        0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,
        0,0,0,0,0,1,0,0,1,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,
        0,0,0,0,1,0,0,0,0,1,0,0,0,0,0,0,
        0,0,0,0,0,1,1,1,1,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
    ],
    # fmt: on
)

c3 = structures.PArray(
    240,
    T.i8(),
    "c3",
    # fmt: off
    inits = [
        1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,1,
        0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,0,
        0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,0,
        0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,0,
        0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,0,
        0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,0,
        0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,0,
        1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,1,
        0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,0,
        0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,0,
        0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,0,
        0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,0,
        0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,0,
        0,0,0,0,0,0,1,0,0,0,0,0,0,1,0,0,
        1,0,0,0,0,0,0,1,0,0,0,0,0,0,1,0
    ],
    # fmt: on
)

c4 = structures.PArray(
    240,
    T.i8(),
    "c4",
    # fmt: off
    inits = [
        0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,
        1,1,1,1,0,0,0,1,1,0,0,0,1,1,1,1,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
        1,1,1,1,0,0,0,1,1,0,0,0,1,1,1,1,
        0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0,
        0,0,0,0,0,0,0,1,1,0,0,0,0,0,0,0
    ],
    # fmt: on
)

cmap = structures.PArray(
    240,
    T.i8(),
    "cmap",
    # fmt: off
    inits = [
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,1,0,0,0,0,0,0,0,0,1,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,
        1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
    ],
    # fmt: on
)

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


class BoxGuy(structures.PStruct):
    x: i8
    y: i8
    width: i8
    height: i8
    butt: i16


box_guy_1 = BoxGuy(64, 80, 15, 15, 12, name="box_guy_1")


class Collision(structures.PStruct):
    L: i8
    R: i8
    U: i8
    D: i8


@PMOSFunc
def bg_collision(object: llvm.PointerType.get()):
    collision = Collision(0, 0, 0, 0, name="collision")

    object = BoxGuy.from_ptr(object)
    left = object.x
    right = left + object.width
    top = object.y
    bot = top + object.height

    # unfortunately eudsl doesn't have implementations for unsigned
    # arithmetic operations, so we have to "cast" to our own UnsignedValue
    if UnsignedValue(top) >= 240:
        pass
    else:
        if cmap[(UnsignedValue(left) >> 4) + (top & 240)] == 1:
            collision.L = collision.L + 1
            collision.U = collision.U + 1

        if cmap[(UnsignedValue(right) >> 4) + (top & 240)] == 1:
            collision.R = collision.R + 1
            collision.U = collision.U + 1

        if UnsignedValue(bot) >= 240:
            pass
        else:
            if cmap[(UnsignedValue(left) >> 4) + (bot & 240)] == 1:
                collision.L = collision.L + 1
                collision.D = collision.D + 1

            if cmap[(UnsignedValue(right) >> 4) + (bot & 240)] == 1:
                collision.R = collision.R + 1
                collision.D = collision.D + 1

    return collision


@PMOSFunc
def draw_bg():
    All_Collision_Maps = structures.PArray(
        4,
        ir.Type.parse("!llvm.ptr"),
        "All_Collision_Maps",
        inits=[c1, c2, c3, c4],
    )

    for y in scf.range_(0, 30):
        for x in scf.range_(0, 32):
            if cmap[((UnsignedValue(y) >> 1) << 4) + (UnsignedValue(x) >> 1)] == 1:
                pnes.ppu.set_tile_at(16, x, y)
            else:
                pnes.ppu.set_tile_at(0, x, y)

    pnes.ppu.ppu_on()


@PMOSFunc
def movement(pad0: T.i8()):
    # check pad0 and move box_guy_1
    if pnes.pad.check_button(pad0, "left"):
        box_guy_1.x = box_guy_1.x - 1
    elif pnes.pad.check_button(pad0, "right"):
        box_guy_1.x = box_guy_1.x + 1

    collision = bg_collision(box_guy_1.ptr())

    if collision.R != 0:
        box_guy_1.x = box_guy_1.x - 1
    if collision.L != 0:
        box_guy_1.x = box_guy_1.x + 1

    if pnes.pad.check_button(pad0, "up"):
        box_guy_1.y = box_guy_1.y - 1
    if pnes.pad.check_button(pad0, "down"):
        box_guy_1.y = box_guy_1.y + 1

    collision = bg_collision(box_guy_1.ptr())

    if collision.D != 0:
        box_guy_1.y = box_guy_1.y - 1
    if collision.U != 0:
        box_guy_1.y = box_guy_1.y + 1


@PMOSFunc
def draw_sprites():
    pnes.ppu.oam_clear()
    pnes.ppu.set_meta_sprite_at(
        pnes.ppu.get_global_meta_sprite(blue_sprite), box_guy_1.x, box_guy_1.y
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

    draw_bg()

    with pnes.InfiniteLoopOp() as loop:
        pnes.ppu.wait_nmi()

        pad0 = pnes.pad.read(0)
        movement(pad0)
        draw_sprites()

    return pnes.create_index(0)
